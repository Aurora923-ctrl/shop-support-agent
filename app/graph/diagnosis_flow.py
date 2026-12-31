"""售后联合诊断子图（场景 1：硬件故障先排障，再按权益快照分流）。

只读诊断：不改任何业务表、不绑定写工具、不产生新的写入口。
写操作全部通过 suggested_actions（create_ticket / quality_refund_form / transfer_human）
交回现有确定性流程，由用户点击后再走原有确认与权限门。

节点：
  after_sales_entry   条件入口：diagnosis_enabled 开 → diagnosis_prepare；关 → prepare_ticket（现状 D2）
  prepare_diagnosis   确定性：取消守卫、锁单（唯一匹配不反问）、读事实、组诊断帧
  decide_diagnosis    有界 ReAct 只读取证（≤2 步）+ 单次结构化决策 + 权益门禁
  diagnosis_reply     确定性渲染：事实块 + 排障步骤 + 预填动作卡（白名单内）+ 留痕
"""
from __future__ import annotations

import logging

from langgraph.types import interrupt

from app.config import settings
from app.core import diagnosis_planner as planner
from app.core import diagnosis_playbook, entitlement_policy, long_term_memory, order_reference, rule_router
from app.core import diagnosis_status as ds
from app.core.refund_clock import business_now
from app.db import diagnosis_repository
from app.graph import nodes
from app.tools import business, engine

logger = logging.getLogger(__name__)

_STATUS_TEXT = {
    "price_protection_7d": {
        "eligible": "价保 7 天窗口内（自下单起算）",
        "expired": "价保 7 天窗口已过（自下单起算）",
        "unverified": "价保资格暂时无法核验（缺少下单时间）",
    },
    "shipping_damage_48h": {
        "eligible": "签收 48 小时破损补发窗口内",
        "expired": "签收已超过 48 小时破损补发窗口",
        "not_delivered": "订单尚未签收，不适用破损补发窗口",
        "unverified": "破损补发资格暂时无法核验（缺少签收时间）",
    },
    "no_reason_return_7d": {
        "eligible": "签收 7 天内可申请无理由退货",
        "expired": "签收已超过 7 天无理由退货窗口",
        "excluded_by_product_flag": "该商品属于定制/生鲜/不支持无理由退货类目",
        "excluded_by_user_fact": "已拆封/已使用，影响无理由退货",
        "unverified": "无理由退货资格暂时无法核验",
    },
    "exchange_7d": {
        "eligible": "签收 7 天内可申请换货",
        "expired": "签收已超过 7 天换货窗口",
        "unverified": "换货资格暂时无法核验",
    },
    "warranty_repair_12m": {
        "in_warranty": "在保修期内（自签收起算）",
        "expired": "已超出保修期",
        "non_electronic": "该商品不适用电子类保修",
        "unverified": "保修资格暂时无法核验",
    },
    "logistics_stalled": {
        "normal": "物流近期有更新或已签收",
        "stalled_over_48h": "物流超过 48 小时未更新",
        "unknown": "物流轨迹暂时无法核验",
    },
}


def _user_text(state) -> str:
    return (nodes._user_text(state) or state.get("resolved_query") or "").strip()


def _order_reference(state, orders: list[dict]) -> str | None:
    """复用公共订单号实体解析函数。"""
    return order_reference.resolve_order_reference(
        _user_text(state), state.get("entities") or {}, orders,
    )


def _match_orders_by_keyword(raw: str, orders: list[dict]) -> list[dict]:
    text = raw or ""
    matched = []
    for order in orders:
        product = str(order.get("product") or "")
        if not product:
            continue
        if product in text:
            matched.append(order)
            continue
        if any(kw in text and kw in product for kw in diagnosis_playbook.DEVICE_KEYWORDS):
            matched.append(order)
    return matched


def _select_item(order_facts: dict, raw: str, entities: dict) -> dict:
    items = order_facts.get("items") or []
    if len(items) == 1:
        return items[0]
    quotes = [q.strip() for q in (entities.get("refund_product_mentions") or [])
              if isinstance(q, str) and q.strip() and q.strip() in raw]
    candidates = []
    for item in items:
        name = item.get("product_name") or ""
        if name and (name in raw or any(q in name for q in quotes)):
            candidates.append(item)
    if len(candidates) == 1:
        return candidates[0]
    return items[0]


def _flatten_facts(order_facts: dict, item: dict) -> dict:
    return {
        "order_id": order_facts.get("order_id") or "",
        "order_status": order_facts.get("order_status") or "",
        "created_at": order_facts.get("created_at"),
        "delivered_at": order_facts.get("delivered_at"),
        "product_id": item.get("product_id") or "",
        "product_name": item.get("product_name") or "",
        "warranty_months": item.get("warranty_months"),
        "is_custom": item.get("is_custom"),
        "is_fresh": item.get("is_fresh"),
        "no_no_reason_return": item.get("no_no_reason_return"),
        "policy_attributes_verified": item.get("policy_attributes_verified"),
        "last_logistics_event_time": order_facts.get("last_logistics_event_time"),
        "last_logistics_status": order_facts.get("last_logistics_status"),
        "item_unit_price": item.get("unit_price"),
        "quantity": item.get("quantity"),
        "product_price": item.get("product_price"),
    }


def _item_options(items: list[dict]) -> list[dict]:
    return [{
        "order_item_id": it["order_item_id"],
        "product_name": it.get("product_name") or "",
        "quantity": it.get("quantity"),
        "line_amount": it.get("line_amount") or "",
    } for it in items]


async def after_sales_entry(state) -> dict:
    """条件入口占位节点：真正分流在 route_after_sales_entry 条件边。"""
    return {}


async def prepare_diagnosis(state) -> dict:
    """确定性准备：取消守卫 → 锁单 → 读事实 → 组装/复用诊断帧。"""
    raw = _user_text(state)
    uid = state.get("user_id") or ""
    status = state.get("diagnostic_flow_status") or ds.IDLE
    existing = dict(state.get("diagnostic_case") or {})

    if status in ds.ACTIVE_STATUSES and rule_router.is_diagnosis_cancel(raw):
        case = {**existing, "stage": ds.CANCELLED}
        return {
            "diagnostic_case": case,
            "diagnostic_flow_status": ds.CANCELLED,
            "diagnostic_decision": {"kind": "cancelled"},
            "trace": {"diagnosis": {"stage": ds.CANCELLED}},
        }

    orders = await business.list_user_orders(uid)
    order_ref = _order_reference(state, orders)
    order_id = None
    if isinstance(order_ref, str) and order_ref != "__ambiguous_order_reference__":
        if await business.owns_order(uid, order_ref):
            order_id = order_ref

    reuse = (
        status in ds.ACTIVE_STATUSES
        and isinstance(existing.get("order_id"), str)
        and existing.get("order_id")
        and existing.get("facts")
        and (order_id is None or order_id == existing.get("order_id"))
    )
    if reuse:
        order_id = existing["order_id"]
    elif order_id is None:
        if not orders:
            case = {**existing, "stage": ds.FAILED}
            return {
                "diagnostic_case": case,
                "diagnostic_flow_status": ds.FAILED,
                "diagnostic_decision": {"kind": "failed", "reason": "no_orders"},
                "trace": {"diagnosis": {"stage": ds.FAILED, "reason": "no_orders"}},
            }
        candidates = _match_orders_by_keyword(raw, orders)
        candidate_ids = {o["order_id"] for o in orders}
        if order_ref is None:
            if len(candidates) == 1:
                order_id = candidates[0]["order_id"]
            elif len(orders) == 1:
                order_id = orders[0]["order_id"]
        if order_id is None:
            message = ("您提到的订单无法验证，请从本人订单中选择要诊断的订单。"
                       if order_ref is not None else "请选择要诊断的订单。")
            while True:
                value = interrupt({
                    "type": "select_order", "orders": orders, "message": message,
                })
                if isinstance(value, dict) and value.get("cancelled") is True:
                    case = {**existing, "stage": ds.CANCELLED}
                    return {
                        "diagnostic_case": case,
                        "diagnostic_flow_status": ds.CANCELLED,
                        "diagnostic_decision": {"kind": "cancelled"},
                        "trace": {"diagnosis": {"stage": ds.CANCELLED}},
                    }
                if isinstance(value, str) and value in candidate_ids:
                    order_id = value
                    break
                message = "未找到该订单，请从本人订单列表中选择。"

    if reuse:
        # 直接复用已存扁平事实与快照输入，避免重复查库（零重复取证）；仍追加本轮新症状与物理事实。
        flat_facts = existing.get("facts") or {}
        item = existing.get("item") or {}
        case = dict(existing)
        prev_symptoms = list(case.get("symptoms") or [])
        if raw and (not prev_symptoms or prev_symptoms[-1] != raw):
            prev_symptoms.append(raw)
        case["symptoms"] = prev_symptoms[-5:]
        merged_user_facts = {**(case.get("user_facts") or {}), **planner.extract_user_facts(raw)}
        case["user_facts"] = merged_user_facts
    else:
        order_facts = await diagnosis_repository.get_order_diagnosis_facts(order_id)
        if order_facts is None or not order_facts.get("items"):
            case = {**existing, "stage": ds.FAILED}
            return {
                "diagnostic_case": case,
                "diagnostic_flow_status": ds.FAILED,
                "diagnostic_decision": {"kind": "failed", "reason": "order_facts_unavailable"},
                "trace": {"diagnosis": {"stage": ds.FAILED, "reason": "order_facts_unavailable"}},
            }
        item = _select_item(order_facts, raw, state.get("entities") or {})
        flat_facts = _flatten_facts(order_facts, item)
        refund_owned = await business.owns_order(uid, order_id)
        prev_symptoms = list(existing.get("symptoms") or []) if existing.get("order_id") == order_id else []
        if raw and (not prev_symptoms or prev_symptoms[-1] != raw):
            prev_symptoms.append(raw)
        case = {
            "case_id": (existing.get("case_id") if existing.get("order_id") == order_id else None)
            or f"diag-{state.get('conversation_id', 0)}-{order_id}-{item['order_item_id']}",
            "order_id": order_id,
            "order_status": order_facts.get("order_status") or "",
            "total_amount": order_facts.get("total_amount") or "",
            "tracking_no": order_facts.get("tracking_no") or "",
            "product_id": item.get("product_id") or "",
            "product_name": item.get("product_name") or "",
            "order_item_id": item.get("order_item_id"),
            "quantity": item.get("quantity"),
            "line_amount": item.get("line_amount") or "",
            "unit_price": item.get("unit_price"),
            "created_at": order_facts.get("created_at"),
            "delivered_at": order_facts.get("delivered_at"),
            "facts": flat_facts,
            "item": item,
            "item_options": _item_options(order_facts.get("items") or [item]),
            "order_options": [{
                "order_id": order_id,
                "product": item.get("product_name") or "",
                "status": order_facts.get("order_status") or "",
                "amount": float(order_facts.get("total_amount") or 0) or 0,
            }],
            "symptoms": prev_symptoms[-5:],
            "user_facts": {**(existing.get("user_facts") or {}), **planner.extract_user_facts(raw)},
            "step_attempts": existing.get("step_attempts") or [],
            "suggested_step_ids": existing.get("suggested_step_ids") or [],
            "evidence_notes": existing.get("evidence_notes") or [],
            "evidence_gathered": bool(existing.get("evidence_gathered")),
            "refund_owned": refund_owned,
            "stage": ds.GATHERING,
            "snapshot": {},
        }
    return {
        "diagnostic_case": case,
        "diagnostic_flow_status": case.get("stage") or ds.GATHERING,
        "diagnostic_decision": {},
        "trace": {"diagnosis": {"stage": case.get("stage") or ds.GATHERING,
                                "order_id": case.get("order_id") or "",
                                "reused_case": bool(reuse)}},
    }


async def decide_diagnosis(state) -> dict:
    """有界只读取证 → 结构化决策 → 权益门禁 → 状态机推进（纯确定性收口）。"""
    case = dict(state.get("diagnostic_case") or {})
    decision_in = state.get("diagnostic_decision") or {}
    if decision_in.get("kind") in {"cancelled", "failed"}:
        return {"diagnostic_decision": decision_in}
    if not case or not case.get("facts"):
        return {
            "diagnostic_case": {**case, "stage": ds.FAILED},
            "diagnostic_flow_status": ds.FAILED,
            "diagnostic_decision": {"kind": "failed", "reason": "case_missing"},
        }

    raw = _user_text(state)
    now = business_now()
    snapshot = entitlement_policy.compute_entitlement_snapshot(
        case["facts"], now, case.get("user_facts"))
    allowed = entitlement_policy.allowed_actions(
        snapshot, case.get("user_facts"), refund_owned=bool(case.get("refund_owned")))
    all_steps = diagnosis_playbook.lookup_steps(case.get("product_name") or "", raw)
    attempts = list(case.get("step_attempts") or [])
    available = [s for s in all_steps if s["step_id"] not in attempts]

    notes = list(case.get("evidence_notes") or [])
    if not case.get("evidence_gathered"):
        try:
            notes = await planner.gather_evidence(
                user_text=raw, case=case, snapshot=snapshot, steps=available,
                conversation_id=int(state.get("conversation_id") or 0),
                user_id=state.get("user_id") or "",
                max_steps=settings.diagnosis_max_tool_steps,
            )
        except Exception:  # noqa: BLE001 —— 取证失败不阻断诊断
            logger.warning("诊断取证失败，降级为确定性事实", exc_info=True)
            notes = []
        # 附带跨会话历史售后情节（如上次已尝试过的无效排障），失败静默降级
        uid = state.get("user_id") or ""
        if uid and settings.ltm_enabled:
            try:
                mem_query = f"{case.get('product_name') or ''} {raw}".strip()
                episodes = await long_term_memory.recall_user_episodes(uid, mem_query, top_k=2)
                for ep in episodes:
                    if ep.get("episode_type") in {"aftersales", "complaint"} and ep.get("summary"):
                        notes.append(f"[跨会话历史售后] {ep['summary']}")
            except Exception:  # noqa: BLE001
                logger.warning("诊断加载跨会话记忆降级", exc_info=True)

    try:
        decision = await planner.decide(
            user_text=raw, case=case, snapshot=snapshot, steps=available,
            allowed_actions=allowed, evidence_notes=notes)
    except Exception:  # noqa: BLE001 —— 模型/中转故障走确定性兜底，不编造动作
        logger.warning("诊断决策模型失败，使用确定性兜底", exc_info=True)
        decision = planner.fallback_decision(raw, allowed_actions=allowed)

    if getattr(decision, "opened", None) is True and not (case.get("user_facts") or {}).get("opened"):
        case["user_facts"] = {**(case.get("user_facts") or {}), "opened": True}
        snapshot = entitlement_policy.compute_entitlement_snapshot(
            case["facts"], now, case["user_facts"])
        allowed = entitlement_policy.allowed_actions(
            snapshot, case["user_facts"], refund_owned=bool(case.get("refund_owned")))

    feedback = decision.feedback
    valid_steps = {s["step_id"]: s for s in available}
    chosen = [sid for sid in decision.chosen_step_ids if sid in valid_steps][:2]
    gate = entitlement_policy.gate_action(decision.proposed_action, allowed)
    action = gate["action"]

    if feedback == "resolved":
        stage = ds.CLOSED
        chosen = []
        suggested: list[str] = []
        action = "none"
    else:
        if feedback == "tried_failed":
            for sid in case.get("suggested_step_ids") or []:
                if sid not in attempts:
                    attempts.append(sid)
        if action != "none":
            stage = ds.RESOLUTION_READY
            suggested = chosen
        elif chosen:
            stage = ds.TROUBLESHOOTING_PENDING
            suggested = chosen
        elif not available and not (case.get("suggested_step_ids") or []):
            # 没有可用排障步骤且模型也没给出动作：确定性转人工兜底，避免死胡同。
            action = "transfer_human"
            stage = ds.RESOLUTION_READY
            suggested = []
        elif feedback == "tried_failed":
            stage = ds.TROUBLESHOOTING_FAILED
            suggested = []
        else:
            stage = ds.TROUBLESHOOTING_PENDING
            suggested = list(case.get("suggested_step_ids") or [])

    case.update({
        "snapshot": snapshot,
        "allowed_actions": allowed,
        "step_attempts": attempts,
        "suggested_step_ids": suggested,
        "evidence_notes": notes[:6],
        "evidence_gathered": True,
        "stage": stage,
    })
    out_decision = {
        "kind": "decision",
        "feedback": feedback,
        "symptom_summary": (decision.symptom_summary or "").strip()[:200],
        "chosen_step_ids": chosen,
        "steps": [dict(valid_steps[sid]) for sid in chosen],
        "proposed_action": decision.proposed_action,
        "action": action,
        "gate_stripped": bool(gate.get("stripped")),
        "gate_reason": gate.get("reason") or "",
        "ask_user": (decision.ask_user or "").strip()[:200],
        "reply_text": (decision.reply_text or "").strip()[:400],
    }
    return {
        "diagnostic_case": case,
        "diagnostic_flow_status": stage,
        "diagnostic_decision": out_decision,
        "trace": {"diagnosis": {
            "stage": stage, "feedback": feedback, "action": action,
            "gate_stripped": bool(gate.get("stripped")),
            "policy_version": snapshot.get("policy_version"),
        }},
    }


def _facts_summary(case: dict, snapshot: dict) -> str:
    channels = snapshot.get("channels") or {}
    warranty = channels.get("warranty_repair_12m") or {}
    no_reason = channels.get("no_reason_return_7d") or {}
    warranty_text = _STATUS_TEXT["warranty_repair_12m"].get(warranty.get("status"), "保修信息未知")
    no_reason_text = _STATUS_TEXT["no_reason_return_7d"].get(no_reason.get("status"), "退货资格未知")
    delivered = case.get("delivered_at") or "未知时间"
    return (f"已核对订单 {case.get('order_id')}（{case.get('product_name')}），"
            f"签收时间 {delivered}；{warranty_text}；{no_reason_text}。")


def _ticket_description(case: dict, decision: dict) -> str:
    step_titles = {s["step_id"]: s["title"] for s in diagnosis_playbook.all_steps()}
    attempts = case.get("step_attempts") or []
    tried = "、".join(step_titles.get(sid, sid) for sid in attempts) or "常规排障"
    symptom = decision.get("symptom_summary") or "硬件故障"
    snapshot = case.get("snapshot") or {}
    channels = snapshot.get("channels") or {}
    warranty_status = (channels.get("warranty_repair_12m") or {}).get("status")
    tail = "申请保修/寄修" if warranty_status == "in_warranty" else "申请售后处理"
    text = (f"[订单{case.get('order_id')} {case.get('product_name')}] {symptom}；"
            f"已尝试排障（{tried}）无效，{tail}。")
    return text[:500]


def _refund_description(case: dict, decision: dict) -> str:
    symptom = decision.get("symptom_summary") or "商品故障"
    text = f"{case.get('product_name')}：{symptom}；已按排障步骤自查无效，申请商品退款。"
    if len(text) < 4:
        text = text + " 申请商品退款。"
    return text[:900]


async def _audit_handoff(state, case: dict, snapshot: dict, decision: dict, action: str) -> None:
    attempts = case.get("step_attempts") or []
    channels = snapshot.get("channels") or {}
    warranty = (channels.get("warranty_repair_12m") or {}).get("status")
    no_reason = (channels.get("no_reason_return_7d") or {}).get("status")
    summary = (f"诊断交接 order={case.get('order_id')} product={case.get('product_name')} "
               f"delivered_at={case.get('delivered_at')} warranty={warranty} "
               f"no_reason_return={no_reason} attempts={','.join(attempts) or '-'} "
               f"action={action} stage={case.get('stage')}")
    try:
        await engine.audit_internal_event(
            int(state.get("conversation_id") or 0), f"diagnosis:{case.get('case_id') or 'case'}"[:64],
            "diagnosis_handoff",
            {"policy_version": snapshot.get("policy_version"),
             "result_kind": action, "executed": False},
            summary, "成功", f"diagnosis_{case.get('stage') or 'handoff'}", 0,
        )
    except Exception:  # noqa: BLE001 —— 审计失败不反拦回复
        logger.warning("诊断交接审计写入失败", exc_info=True)


async def diagnosis_reply(state) -> dict:
    """确定性出口：组装事实块、步骤渲染、白名单动作卡与留痕。"""
    decision = state.get("diagnostic_decision") or {}
    kind = decision.get("kind")
    case = dict(state.get("diagnostic_case") or {})

    if kind == "cancelled":
        return {
            "answer": "已取消本次售后诊断，未创建工单或退款申请。您可以继续提问。",
            "suggested_actions": [],
            "diagnostic_flow_status": ds.CANCELLED,
            "diagnostic_case": {**case, "stage": ds.CANCELLED},
            "trace": {"diagnosis": {"stage": ds.CANCELLED}},
        }
    if kind == "failed":
        reason = decision.get("reason") or "failed"
        if reason == "no_orders":
            answer = "没有查到您名下的订单，暂时无法核对售后资格。您可以直接提供订单号，或转接人工客服协助处理。"
        elif reason == "order_facts_unavailable":
            answer = "没有查到该订单的完整明细，暂时无法核对售后资格，建议转接人工客服确认。"
        else:
            answer = "本次售后诊断未能完成，您可以重新描述问题或转接人工客服。"
        return {
            "answer": answer,
            "suggested_actions": [{"type": "transfer_human"}],
            "diagnostic_flow_status": ds.FAILED,
            "diagnostic_case": {**case, "stage": ds.FAILED},
            "trace": {"diagnosis": {"stage": ds.FAILED, "reason": reason}},
        }

    if not case or kind != "decision":
        return {
            "answer": "抱歉，本次售后诊断没有取得有效结果，建议转接人工客服协助处理。",
            "suggested_actions": [{"type": "transfer_human"}],
            "diagnostic_flow_status": ds.FAILED,
            "trace": {"diagnosis": {"stage": ds.FAILED, "reason": "missing_decision"}},
        }

    snapshot = case.get("snapshot") or {}
    feedback = decision.get("feedback") or "initial"
    action = decision.get("action") or "none"
    stage = case.get("stage") or ds.TROUBLESHOOTING_PENDING
    actions: list[dict] = []

    if feedback == "resolved":
        answer = "太好了，问题已经解决。本次没有创建工单或退款申请，如后续再出现异常可以随时找我。"
    else:
        parts: list[str] = []
        if decision.get("reply_text"):
            parts.append(decision["reply_text"])
        parts.append(_facts_summary(case, snapshot))
        steps = decision.get("steps") or []
        if steps:
            lines = [f"{i + 1}. {s['title']}：{s['text']}" for i, s in enumerate(steps)]
            parts.append("建议先按下面步骤自查：\n" + "\n".join(lines))
        if decision.get("ask_user"):
            parts.append(decision["ask_user"])
        if action == "create_ticket":
            actions.append({
                "type": "create_ticket",
                "draft": {"ticket_type": "售后", "description": _ticket_description(case, decision)},
            })
            parts.append("我可以帮您预填一张售后工单，点击下方按钮核对后再提交。")
            await _audit_handoff(state, case, snapshot, decision, action)
        elif action == "quality_refund_form":
            if case.get("refund_owned"):
                description = _refund_description(case, decision)
                item_options = case.get("item_options") or [{
                    "order_item_id": case.get("order_item_id"),
                    "product_name": case.get("product_name") or "",
                    "quantity": case.get("quantity"),
                    "line_amount": case.get("line_amount") or "",
                }]
                draft = {
                    "order_item_id": case.get("order_item_id"),
                    "product_name": case.get("product_name") or "",
                    "quantity": case.get("quantity"),
                    "line_amount": case.get("line_amount") or "",
                    "order_id": case.get("order_id") or "",
                    "conversation_id": int(state.get("conversation_id") or 0),
                    "description": description,
                    "item_options": item_options,
                    "order_options": case.get("order_options") or [],
                }
                actions.append({"type": "quality_refund_form", "draft": draft})
                parts.append("可以尝试申请商品退款，已为您预填申请入口，提交前请核对。")
                await _audit_handoff(state, case, snapshot, decision, action)
            else:
                # 严格归属不满足（如仅白名单可读的演示单）时，不发放会被后端拒绝的退款卡。
                actions.append({"type": "transfer_human"})
                parts.append("该订单暂不支持直接发起退款申请，可转接人工客服进一步核实。")
        elif action == "transfer_human":
            actions.append({"type": "transfer_human"})
            parts.append("如仍需人工协助，可点击下方按钮转接人工客服。")
            await _audit_handoff(state, case, snapshot, decision, action)
        if not steps and not decision.get("ask_user") and action == "none":
            actions.append({"type": "transfer_human"})
            parts.append("如情况仍未改善，可点击下方按钮转接人工客服进一步排查。")
            await _audit_handoff(state, case, snapshot, decision, "transfer_human")
        answer = "\n".join(part for part in parts if part)

    return {
        "answer": answer,
        "suggested_actions": actions,
        "diagnostic_flow_status": stage,
        "diagnostic_case": case,
        "trace": {"diagnosis": {
            "stage": stage, "feedback": feedback, "action": action,
            "gate_stripped": bool(decision.get("gate_stripped")),
        }},
    }