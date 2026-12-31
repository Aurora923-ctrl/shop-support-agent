import asyncio
import json
import logging
import re
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from app.config import settings
from app.core import rule_router, route_classifier
from app.core import diagnosis_status as ds
from app.core import memory
from app.core import query_gap, query_understanding, retrieval, selfcheck, trust_boundary
from app.core.confidence import compute_evidence_confidence, snapshot_from_hits
from app.core.llm import get_chat_model
from app.core.observability import tag_execution_route
from app.core.prompts import (
    AGENT_SYSTEM, COMPLAINT_REPLY_TEXT, FALLBACK_REPLY_TEXT,
    SCRIPT_REPLY_CHITCHAT, SCRIPT_REPLY_OTHER,
)
from app.db import repository
from app.graph import direct_query, ticket_flow
from app.graph.routing import evidence_retry_block
from app.graph import route_policy
from app.services import knowledge_read_service
from app.tools import business, engine, registry

logger = logging.getLogger(__name__)

COMPLAINT_REPLY = COMPLAINT_REPLY_TEXT
FALLBACK_REPLY = FALLBACK_REPLY_TEXT


def _user_text(state) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content or ""
    return ""


def _history_text(state, max_turns: int = 6) -> str:
    """摘要行 + 滑窗内最近若干轮(不含本轮最后一条 human),供任务路由理解上下文。
    先按摘要边界切窗再取尾——跨滑窗的指代(「最开始那个订单」)靠摘要行兜住。"""
    msgs = memory.build_window(state.get("messages", []),
                               state.get("summary_upto_msg_id") or 0,
                               state.get("layer1_from_msg_id") or 0)
    prior = msgs[:-1] if msgs else []
    lines = []
    for m in prior[-max_turns:]:
        role = "用户" if isinstance(m, HumanMessage) else "客服"
        text = m.content if isinstance(m.content, str) else ""
        if text:
            lines.append(f"{role}:{text}")
    body = "\n".join(lines)
    head = memory.summary_line(state.get("summary"))
    return f"{head}\n{body}".strip() if head else body


def _route_workflow_context(state) -> str:
    """Pass only the active flow's small, user-visible context needed to resolve references."""
    context = {}
    for key in ("ticket_flow_status", "ticket_missing_fields", "presales_flow_status",
                "presales_sql_status", "refund_selection_cancelled", "diagnostic_flow_status"):
        value = state.get(key)
        if value not in (None, "", "idle", [], False):
            context[key] = value
    products = state.get("presales_candidates") or []
    if products:
        context["presales_candidates"] = [
            {key: item.get(key) for key in ("product_id", "product_name", "spec") if item.get(key)}
            for item in products[:5]
        ]
    refund_items = state.get("refund_items") or []
    if refund_items:
        context["refund_items"] = [
            {key: item.get(key) for key in ("product_id", "product_name", "sku") if item.get(key)}
            for item in refund_items[:5]
        ]
    diag_case = state.get("diagnostic_case") or {}
    if (diag_case and state.get("diagnostic_flow_status")
            in (ds.ACTIVE_STATUSES | {ds.GATHERING})):
        context["diagnostic_case"] = {
            key: diag_case.get(key) for key in ("order_id", "product_name", "suggested_step_ids")
            if diag_case.get(key)
        }
    return json.dumps(context, ensure_ascii=False, separators=(",", ":")) if context else ""


async def script_reply(state) -> dict:
    """fallback_script 出口:闲聊/其他 兜底话术(零模型),按 task 分文案——闲聊把话题引回产品,
    其他请用户说具体些。分流后立即命中、不进 Agent。
    (与知识路证据弱的 fallback_reply 是两码事,名字相近但不同节点、不同触发点,勿混。)"""
    text = state.get("route_clarification") or (
        SCRIPT_REPLY_CHITCHAT if state.get("execution_route") == "chitchat" else SCRIPT_REPLY_OTHER
    )
    return {"answer": text, "trace": {"route": "fallback_script"}}


async def complaint_reply(state) -> dict:
    """投诉:安抚话术 + 转人工/建工单两个可选项,用户选择后由前端调用对应 API。"""
    actions = [
        {"type": "transfer_human"},
        {"type": "create_ticket",
         "draft": {"description": _user_text(state), "ticket_type": "投诉"}},
    ]
    return {"answer": COMPLAINT_REPLY, "suggested_actions": actions,
            "trace": {"route": "complaint"}}


async def handoff_reply(state) -> dict:
    """明确转人工只提供人工入口，不把它升级成建工单写操作。"""
    return {
        "answer": "好的，我为您提供人工客服入口，本次不会自动创建工单。",
        "suggested_actions": [{"type": "transfer_human"}],
        "trace": {"route": "handoff"},
    }


def _ticket_call(state) -> dict:
    draft = state.get("ticket_draft") or {}
    return {
        "name": "create_ticket",
        "id": str(state.get("ticket_idempotency_key") or "ticket-flow")[:64],
        "args": {
            "description": str(draft.get("description") or "").strip(),
            "ticket_type": draft.get("ticket_type") or "",
        },
    }


async def prepare_ticket(state) -> dict:
    """准备一个确定性工单草稿；模型不再决定是否发起写操作。

    每个请求只准备一张工单。等待补字段时合并原草稿；描述来自用户原文。
    """
    text = state.get("resolved_query") or _user_text(state)
    existing = dict(state.get("ticket_draft") or {})
    status = state.get("ticket_flow_status")

    if status == "awaiting_fields" and rule_router.is_ticket_cancel(text):
        return {
            "ticket_flow_status": "cancelled",
            "ticket_confirmed": False,
            "ticket_confirmation_valid": True,
            "trace": {"ticket_prepare": "cancelled_while_clarifying"},
        }

    if status == "awaiting_fields" and existing:
        extracted = ticket_flow.build_ticket_drafts(text)[0]
        draft = {
            "description": existing.get("description") or extracted.get("description", ""),
            "ticket_type": existing.get("ticket_type") or extracted.get("ticket_type", ""),
        }
        origin_id = int(
            state.get("ticket_origin_message_id")
            or state.get("current_message_id")
            or 0
        )
    else:
        separate_tickets_requested = ticket_flow.requests_separate_tickets(text)
        draft = ticket_flow.build_ticket_drafts(text)[0]
        if separate_tickets_requested:
            draft = {**draft, "description": ""}
        origin_id = int(state.get("current_message_id") or 0)

    missing = ticket_flow.missing_fields(draft)
    if status != "awaiting_fields" and ticket_flow.requests_separate_tickets(text):
        missing.append("single_issue_selection")
    flow_status = "awaiting_fields" if missing else "awaiting_confirmation"
    cid = int(state.get("conversation_id") or 0)
    idempotency_key = f"ticket:{cid}:{origin_id}:0"
    return {
        "ticket_draft": draft,
        "ticket_missing_fields": missing,
        "ticket_flow_status": flow_status,
        "ticket_origin_message_id": origin_id,
        "ticket_idempotency_key": idempotency_key,
        "ticket_confirmed": False,
        "ticket_confirmation_valid": False,
        "ticket_error": "",
        "trace": {
            "ticket_prepare": {
                "status": flow_status,
                "missing_fields": missing,
            }
        },
    }


async def ticket_clarify_reply(state) -> dict:
    missing = set(state.get("ticket_missing_fields") or [])
    if "single_issue_selection" in missing:
        answer = (
            "每次只能登记一项问题。请先说明本次优先处理哪一项；"
            "其他问题需要之后分别提交。"
        )
    elif "description" in missing:
        answer = "请补充一下具体遇到的问题，我再为您登记工单。"
    else:
        answer = "请问您要登记售后、投诉还是咨询工单？"
    return {
        "answer": answer,
        "ticket_flow_status": "awaiting_fields",
        "trace": {"route": "ticket_clarify"},
    }


async def confirm_ticket(state) -> dict:
    draft = state.get("ticket_draft") or {}
    decision = interrupt({
        "type": "confirm_ticket",
        "preview": {
            "ticket_type": draft.get("ticket_type", "咨询"),
            "description": draft.get("description", ""),
        },
    })
    valid = (
        isinstance(decision, dict)
        and isinstance(decision.get("confirmed"), bool)
    )
    confirmed = valid and decision.get("confirmed") is True
    return {
        "ticket_confirmed": confirmed,
        "ticket_confirmation_valid": valid,
        "ticket_flow_status": "executing" if confirmed else "cancelled",
        "trace": {
            "ticket_confirmation": {
                "valid": valid,
                "confirmed": confirmed,
            }
        },
    }


async def execute_ticket(state) -> dict:
    """确认后通过统一执行引擎执行一次写操作，结果不再回到模型。"""
    draft = state.get("ticket_draft") or {}
    material_snapshot = {
        "ticket_type": draft.get("ticket_type", "咨询"),
        "description": draft.get("description", ""),
        "origin_message_id": int(state.get("ticket_origin_message_id") or 0),
        "issue_index": 0,
    }
    idempotency_key = state.get("ticket_idempotency_key")
    conversation_id = int(state.get("conversation_id") or 0)
    user_id = state.get("user_id", "")
    specs = {spec.name: spec for spec in await registry.get_all_specs()}
    ticket_no = ""
    run = None
    try:
        run = await engine.execute_tool_call(
            _ticket_call(state), conversation_id, specs, confirmed=True,
            user_id=user_id, idempotency_key=idempotency_key,
            ticket_material_snapshot=material_snapshot,
            control_version=state.get("control_version"),
        )
    except Exception:
        # A tool/audit/checkpoint boundary can fail after the DB commit. Query only
        # this server-created operation key and the exact confirmed payload.
        logger.exception("工单执行返回异常,按原操作键核验 conv=%s", conversation_id)
    if run is not None and run.ok:
        try:
            ticket_no = str(json.loads(run.tool_message.content).get("ticket_no") or "")
        except (json.JSONDecodeError, AttributeError, TypeError):
            ticket_no = ""
    if not ticket_no and idempotency_key:
        try:
            ticket_no = await repository.get_ticket_by_idempotency_key(
                conversation_id, idempotency_key,
                str(material_snapshot["description"]),
                str(material_snapshot["ticket_type"]), material_snapshot, user_id,
            ) or ""
        except Exception:
            logger.exception("工单结果无法按原键核验 conv=%s key=%s",
                             conversation_id, idempotency_key)
    # 查询原单可能恢复到已提交成功；ToolRun 若在审计/回执环节失败，不应覆盖权威 DB 结果。
    success = bool(ticket_no)
    return {
        "ticket_created": success,
        "ticket_no": ticket_no,
        "ticket_flow_status": "completed" if success else "failed",
        "ticket_error": (
            "" if success else
            run.tool_message.content if run is not None else "ticket_result_unavailable"
        ),
        "trace": {
            "ticket_execute": {
                "status": run.status if run is not None else "结果待核验",
                "success": success,
            }
        },
    }


async def ticket_cancelled_reply(state) -> dict:
    """取消和错误 resume 都通过权限门留审计，且确定性说明没有写入。"""
    specs = {spec.name: spec for spec in await registry.get_all_specs()}
    valid = bool(state.get("ticket_confirmation_valid"))
    note = (
        "用户在工单预览卡片上点了取消，本次不建单。"
        if valid
        else "工单确认数据无效，本次不建单。"
    )
    await engine.execute_tool_call(
        _ticket_call(state),
        int(state.get("conversation_id") or 0),
        specs,
        confirmed=False,
        user_id=state.get("user_id", ""),
        idempotency_key=state.get("ticket_idempotency_key"),
        deny_note=note,
    )
    answer = (
        "已取消，本次不会创建工单。"
        if valid
        else "确认信息无效，本次不会创建工单。"
    )
    return {
        "answer": answer,
        "ticket_created": False,
        "ticket_no": "",
        "ticket_draft": {},
        "ticket_missing_fields": [],
        "ticket_flow_status": "cancelled",
        "trace": {"route": "ticket_cancelled"},
    }


async def ticket_failure_reply(state) -> dict:
    return {
        "answer": (
            "抱歉，工单系统暂时不可用，目前无法确认工单是否创建成功。"
            "请不要重复提交，建议转人工客服核对。"
        ),
        "ticket_created": False,
        "ticket_no": "",
        "ticket_flow_status": "failed",
        "suggested_actions": [{"type": "transfer_human"}],
        "trace": {"route": "ticket_failed"},
    }


async def fallback_reply(state) -> dict:
    """置信度兜底:证据弱回兜底话术,并把问题落低置信池留给数据飞轮
    (source 打对标签 retrieval_low_conf/self_check,随条存召回快照给审核页)。
    话术让用户「联系人工客服」,转人工按钮就得一并递给前端(actions 帧),不能光嘴上说。"""
    source = state.get("fallback_source") or "retrieval_low_conf"
    signals = state.get("trace", {}).get("confidence_signals") or {}
    reason = (f"evidence_confidence={state.get('evidence_confidence', 0.0):.3f} "
              f"signals={json.dumps(signals, ensure_ascii=False)}")
    if source == "self_check":
        reason += f" self_check={state.get('trace', {}).get('self_check', '')}"
    elif source == "milvus_unavailable":
        reason += f" milvus={state.get('trace', {}).get('retrieval_reason', 'unavailable')}"
    # 补检留痕(D9):仅当循环真正跑过(轮次>0 或有补检查询)才追加,关闭态 reason 逐字节不变。
    agentic_rounds = int(state.get("agentic_round") or 0)
    agentic_queries = state.get("agentic_queries") or []
    agentic_trace = state.get("trace", {}).get("agentic_rag") or {}
    if agentic_rounds > 0 or agentic_queries or agentic_trace.get("last_action"):
        reason += (f" agentic_rounds={agentic_rounds} "
                   f"queries={json.dumps(agentic_queries, ensure_ascii=False)}")
        stop = agentic_trace.get("stop_reason")
        if stop:
            reason += f" agentic_stop={stop}"
    # 快照语义三态:走了检索且有召回=列表;走了检索但零命中=[](审核页显示「已检索,零命中」,
    # 这是"真缺知识"的强信号);没走检索(非知识路兜底,fallback_source 为空)=NULL。
    walked_retrieval = bool(state.get("fallback_source"))
    snapshot = state.get("retrieved_snapshot") or ([] if walked_retrieval else None)
    try:
        await repository.insert_low_confidence(
            state.get("conversation_id"), _user_text(state), source, reason,
            retrieved_chunks=snapshot,
        )
    except Exception:  # noqa: BLE001 —— 低置信入池失败不得反杀兜底回复
        logger.warning("低置信问题入池失败(不影响兜底回复) conv=%s source=%s",
                       state.get("conversation_id"), source, exc_info=True)
    return {"answer": FALLBACK_REPLY,
            "suggested_actions": [{"type": "transfer_human"}],
            "trace": {"route": "fallback"}}


async def route_request(state) -> dict:
    """规则完整命中则短路；否则单次调用上下文模型直接提出出口。"""
    raw = _user_text(state)
    execution_route = "clarify"
    source = "context_router"
    clarification = ""
    resolved = raw or state.get("resolved_query") or ""
    reason = ""
    result = None
    model_attempted = False
    fast = rule_router.match(raw, state)
    if fast:
        execution_route, reason = fast
        source = "state_rule"
        if execution_route == "clarify":
            clarification = "已取消当前待处理流程，本次不会执行写入。"
    else:
        workflow = _route_workflow_context(state)
        try:
            model_attempted = True
            result = await route_classifier.classify(raw, _history_text(state), workflow)
            execution_route = result.execution_route
            resolved = result.resolved_query or raw
            clarification = result.clarification or ""
            reason = f"context_route:{execution_route}"
        except Exception as exc:
            logger.warning("上下文路由识别失败(%s)，安全澄清", type(exc).__name__)
            execution_route, source, reason = "clarify", "safe_fallback", "route_router_error"
            clarification = "抱歉，我没能确定您现在要办理什么，请再具体说一下。"

    entities = {}
    if result:
        entities = {key: value for key, value in {
            "order_id": result.order_id, "ticket_no": result.ticket_no,
            "refund_id": result.refund_id,
            "refund_product_mentions": result.refund_product_mentions,
            "refund_issue_quote": result.refund_issue_quote,
            "product_ids": result.product_ids,
            "cart_quantity": result.cart_quantity,
        }.items() if value is not None}
        entities.update(result.entities or {})
    model_calls = 1 if model_attempted else 0
    validated_route = route_policy.resolve(
        execution_route=execution_route, source_layer=source, reason_code=reason,
        model_call_count=model_calls, clarification=clarification, state=state,
        route_context={
            "order_id": (result.order_id if result else None) or state.get("order_id"),
            "entities": entities, "resolved_query": resolved,
            "sub_tasks": (list(result.sub_tasks) if result and hasattr(result, "sub_tasks") else []),
        },
    )
    route = validated_route.execution_route
    eligible = validated_route.direct_query_eligible
    dq_reason = validated_route.direct_query_reason
    tag_execution_route(route)
    # 活跃诊断帧在用户明确转向其他业务任务时归档，不把旧案带进其他流程（同话题继续 repair_or_warranty 则不归档）。
    diag_archive: dict = {}
    diag_archive_trace: dict = {}
    if state.get("diagnostic_flow_status") in ds.ACTIVE_STATUSES and route != "repair_or_warranty":
        diag_archive = {"diagnostic_flow_status": ds.ARCHIVED, "diagnostic_case": {}}
        diag_archive_trace = {"diagnostic_archived": True}
    return {
        "route_source_layer": source, "route_clarification": validated_route.clarification,
        "resolved_query": resolved, "entities": entities,
        "execution_route": route, "route_reason": validated_route.reason_code,
        "multi_agent_tasks": list(validated_route.multi_agent_tasks),
        "direct_query_eligible": eligible,
        "direct_query_reason": dq_reason,
        **diag_archive,
        "trace": {"execution_route": route, "route_source_layer": source, "route": route,
                  "route_reason": validated_route.reason_code,
                  "route_model_call_count": model_calls,
                  "direct_query_eligible": eligible,
                  "direct_query_reason": dq_reason,
                  **diag_archive_trace},
    }


def _merge_hits(*lists: list[dict]) -> list[dict]:
    """跨轮/跨查询合并:按 chunk id 去重,同 id 保留最高 rerank_score,降序截断 top_k。
    精排锚定用户原话保证跨轮分数同口径可比(循环 Spec §3.4);生成上下文不膨胀。"""
    merged: dict = {}
    for lst in lists:
        for h in lst:
            cur = merged.get(h["id"])
            if cur is None or h["rerank_score"] > cur["rerank_score"]:
                merged[h["id"]] = h
    ranked = sorted(merged.values(), key=lambda h: h["rerank_score"], reverse=True)
    return ranked[:settings.rerank_top_k]


def _agentic_dict(state, **updates) -> dict:
    """trace.agentic_rag 累加:merge_dict 是浅合并(整键覆盖),故每次写都带上旧键防丢。"""
    old = (state.get("trace") or {}).get("agentic_rag") or {}
    return {**old, **updates}


def _agentic_active() -> bool:
    """开启 Agentic RAG 才写 agentic 状态/trace。"""
    return settings.agentic_rag_enabled


def _citations_from(hits: list[dict]) -> list[dict]:
    arranged = retrieval.arrange_head_tail(hits)
    return [
        {"n": i + 1, "id": h["id"], "section_path": h["section_path"],
         "question": h["question"], "answer": h["answer"], "content_type": h["content_type"]}
        for i, h in enumerate(arranged)
    ]


async def retrieve_knowledge(state) -> dict:
    """知识类强制检索(复用 RAG 检索器):产出编号证据 + 证据强弱信号。
    置信度闸(四信号加权,阈值评估集校准)+ selfcheck 语义闸,闸位不动:检索后、进 Agent 前。
    P0-1:轮次 0 与改造前完全一致;轮次 n>0 走有界补检(合并去重后过同一道闸)。
    快照规则:只要走了检索就存 Top3 快照,闸不过随落池写库,闸都过留 state 供事后回捞。"""
    query_raw = _user_text(state)
    round_no = int(state.get("agentic_round") or 0)
    # gap 判 stop 优先于轮次 dispatch:即使首轮 gap 就 stop(agentic_round 仍 0),也不重跑 round0,
    # 直接留痕后由 route_evidence_gate 落 weak,避免 stop→重检索→再 stop 的死循环。
    if state.get("agentic_stop_reason"):
        return {"trace": {"agentic_rag": {**_agentic_dict(state),
                                          "stop_reason": state["agentic_stop_reason"],
                                          "retrieved": False}}}
    if round_no > 0:
        return await _retrieve_gap_round(state, query_raw, round_no)

    res = await knowledge_read_service.search_verified_knowledge(
        query_raw,
        query_understanding_mod=query_understanding,
        retrieval_mod=retrieval,
        selfcheck_mod=selfcheck,
    )
    if res.status == "milvus_unavailable":
        return {
            "evidence_confidence": 0.0,
            "retrieved_snapshot": [],
            "evidence_strong": False,
            "fallback_source": "milvus_unavailable",
            "trace": {
                "forced_rag": True,
                "retrieval_status": "degraded",
                "retrieval_reason": res.retrieval_reason,
                "evidence_confidence": 0.0,
            },
        }

    base = {"evidence_confidence": res.evidence_confidence,
            "retrieved_snapshot": res.snapshot}
    if _agentic_active():
        base["agentic_hits"] = res.hits
        base["agentic_deadline"] = time.monotonic() + settings.agentic_rag_turn_budget_seconds
    ag0 = (_agentic_dict(state, seed_query=res.seed_query, round=0, rounds=0, queries=[])
           if _agentic_active() else None)

    def _tr(extra: dict) -> dict:
        t = {"forced_rag": True, "evidence_confidence": res.evidence_confidence,
             "confidence_signals": res.confidence_signals, **extra}
        if ag0 is not None:
            t["agentic_rag"] = ag0
        return t

    if not res.evidence_strong:
        extra = {"self_check": res.self_check_reason} if res.fallback_source == "self_check" else {}
        return {**base, "evidence_strong": False, "fallback_source": res.fallback_source,
                "trace": _tr(extra)}

    return {**base, "evidence_strong": True, "evidence": res.evidence_text,
            "citations": res.citations, "trace": _tr({})}


async def _retrieve_gap_round(state, query_raw: str, round_no: int) -> dict:
    """补检轮(n>0):消费 gap_rewrite 产出的待检查询,各查一遍合并去重,重算置信度+selfcheck。
    精排恒锚定用户原话(跨轮分数可比);任一轮 Milvus 故障立即终止按现状降级(不重试基础设施)。
    gap 判 stop(待检为空)时不检索、零额外调用,保留上一轮闸结论,由 gate 落 weak。"""
    pending = state.get("agentic_pending_queries") or []
    stop_reason = state.get("agentic_stop_reason") or ""
    ag = _agentic_dict(state)
    if stop_reason or not pending:
        return {"trace": {"agentic_rag": {**ag, "round": round_no,
                                          "stop_reason": stop_reason or "no_queries",
                                          "retrieved": False}}}
    existing = state.get("agentic_hits") or []
    seed = ag.get("seed_query") or query_raw
    new_lists = []
    try:
        for q in pending:
            new_lists.append(await retrieval.search_knowledge(
                q, strategy="hybrid_rerank", bm25_text=q,
                rerank_query=query_raw, split=False))
    except retrieval.RetrievalUnavailable as exc:
        return {"evidence_confidence": 0.0, "retrieved_snapshot": [],
                "evidence_strong": False, "fallback_source": "milvus_unavailable",
                "agentic_pending_queries": [],
                "trace": {"forced_rag": True, "retrieval_status": "degraded",
                          "retrieval_reason": exc.reason, "evidence_confidence": 0.0,
                          "agentic_rag": {**ag, "round": round_no, "degraded": exc.reason}}}
    merged = _merge_hits(existing, *new_lists)
    old_ids = {x["id"] for x in existing}
    new_ids = [h["id"] for h in merged if h["id"] not in old_ids]
    conf_before = float(state.get("evidence_confidence") or 0.0)
    conf = compute_evidence_confidence(merged)
    base = {"evidence_confidence": conf.score, "retrieved_snapshot": snapshot_from_hits(merged),
            "agentic_hits": merged, "agentic_pending_queries": [], "agentic_stop_reason": ""}
    round_rec = {"round": round_no, "queries": pending, "new_hit_ids": new_ids,
                 "conf_before": conf_before, "conf_after": conf.score,
                 "merged_count": len(merged)}
    records = list(ag.get("queries") or [])
    if records and records[-1].get("round") == round_no:
        records[-1] = {**records[-1], **round_rec}
    else:
        records.append(round_rec)
    ag_upd = {**ag, "round": round_no, "rounds": round_no, "queries": records,
              "conf_delta": round(conf.score - conf_before, 4)}

    def _tr(extra: dict) -> dict:
        return {"forced_rag": True, "evidence_confidence": conf.score,
                "confidence_signals": conf.signals, "agentic_rag": ag_upd, **extra}

    if conf.score < settings.evidence_confidence_threshold:
        return {**base, "evidence_strong": False, "fallback_source": "retrieval_low_conf",
                "trace": _tr({})}
    ev_texts = [f"{h['question']} {h['answer']}" for h in merged]
    chk = await selfcheck.check_sufficient(seed, ev_texts)
    if not chk["useful"]:
        return {**base, "evidence_strong": False, "fallback_source": "self_check",
                "trace": _tr({"self_check": chk["reason"]})}
    citations = _citations_from(merged)
    return {**base, "evidence_strong": True, "evidence": _evidence_text(citations),
            "citations": citations, "trace": _tr({})}


async def gap_rewrite(state) -> dict:
    """缺口分析→补检查询(模型只填槽,服务端校验,见 query_gap)。
    requery:写待消费查询、推进轮次、累积历史;stop:写 stop_reason、不推进轮次,
    下一轮 retrieve 空转后由 route_evidence_gate 落 weak(fail-safe,最多回到今天的拒答)。"""
    prev_round = int(state.get("agentic_round") or 0)
    round_no = prev_round + 1
    ag = _agentic_dict(state)
    seed = ag.get("seed_query") or state.get("resolved_query") or _user_text(state)
    used = [seed] + list(state.get("agentic_queries") or [])
    plan = await query_gap.plan_gap_queries(
        user_raw=_user_text(state), seed_query=seed,
        evidence_snapshot=state.get("retrieved_snapshot") or [],
        selfcheck_reason=(state.get("trace") or {}).get("self_check") or "",
        signals=(state.get("trace") or {}).get("confidence_signals") or {},
        used_queries=used, round_no=round_no,
        max_queries=settings.agentic_rag_max_queries_per_round)
    records = list(ag.get("queries") or [])
    if plan["action"] == "requery":
        qs = plan["queries"]
        records.append({"round": round_no, "focus": plan["focus"], "queries": qs,
                        "stop_reason": ""})
        return {"agentic_round": round_no, "agentic_pending_queries": qs,
                "agentic_stop_reason": "",
                "agentic_queries": list(state.get("agentic_queries") or []) + qs,
                "trace": {"agentic_rag": {**ag, "rounds": round_no, "queries": records,
                                          "last_action": "requery", "last_focus": plan["focus"]}}}
    records.append({"round": round_no, "focus": plan["focus"], "queries": [],
                    "stop_reason": plan["stop_reason"]})
    return {"agentic_round": prev_round, "agentic_pending_queries": [],
            "agentic_stop_reason": plan["stop_reason"],
            "trace": {"agentic_rag": {**ag, "queries": records, "last_action": "stop",
                                      "stop_reason": plan["stop_reason"]}}}


async def confidence_check(state) -> dict:
    """置信度兜底(生成前证据闸)的实体节点:留痕门控决策供可观测;
    强/弱/retry 的实际分流在其后条件边 route_evidence_gate。"""
    decision = "strong" if state.get("evidence_strong") else "weak"
    trace = {"confidence": decision}
    if _agentic_active():
        trace["agentic_rag"] = _agentic_dict(
            state, enabled=settings.agentic_rag_enabled,
            rounds=int(state.get("agentic_round") or 0),
            gate=decision)
    return {"trace": trace}


def _trust_active() -> bool:
    """信任边界是否启用。"""
    return settings.trust_boundary_enabled


def _evidence_text(citations) -> str:
    """构造编号证据；激活时对每条问/答做指令中和，原始 citations 保留不变（不污染引用）。"""
    if not _trust_active():
        return "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    return "\n".join(
        f"[{c['n']}] {trust_boundary.neutralize_external_text(c['question'])}: "
        f"{trust_boundary.neutralize_external_text(c['answer'])}"
        for c in citations)


_KNOWLEDGE_EVIDENCE_HINT = (
    "\n\n## 已检索到的知识证据(请据此作答,每个关键结论后标注来源编号如[1];"
    "证据已给,不要再调用 query_faq;仍可按需调用订单/物流等工具)\n"
    "型号编号逐字复制证据里的写法,证据里没有的型号不要写;带条件的结论要连条件一起说。"
    "图谱证据若给出枚举总数和完整清单,必须逐项列全,不得只按类别概括或省略实体。\n"
)


def _turn_context(state) -> str:
    """把本轮跨会话长期画像、会话摘要与知识检索证据放入动态材料块（不污染静态 SystemMessage）。"""
    parts = []
    profile = (state.get("user_memory_profile") or "").strip()
    if profile:
        parts.append("\n\n" + profile)        # 长期画像排最前:跨会话稳定偏好
    summary_block = memory.format_summary_block(state.get("summary"))
    if summary_block:
        parts.append("\n\n" + summary_block)  # 摘要排其次:本会话更早发生的事
    if state.get("evidence"):
        evidence = state["evidence"]
        if _trust_active():
            evidence = trust_boundary.fence(
                evidence, "rag", settings.external_content_max_chars)
        parts.append(_KNOWLEDGE_EVIDENCE_HINT + evidence)
    return "".join(parts)  # 长期画像 → 会话摘要 → 本轮检索证据，顺序稳定。


TURN_CTX_ID = "turn-ctx"   # 哨兵:日志里据此把注入块跟真实用户消息分开。只能用 id 不能用 name
                           # ——name 会被序列化发给上游,改变请求字节;id 不会。


def _with_turn_context(window: list, turn_ctx: str) -> list:
    """把本轮材料插在滑窗里最后一条用户消息之后。

    插在这个位置而不是整个列表末尾,是为了 ReAct 轮内也能命中前缀缓存:第 2 步的
    [Sys, 用户问, 材料, AI, Tool] 完整包含第 1 步的 [Sys, 用户问, 材料] 作前缀;
    追加到末尾则第 2 步变成 [Sys, 用户问, AI, Tool, 材料],公共前缀只到用户问那条。
    窗口里没有用户消息(极端裁剪回退分支)时退化成追加到末尾,不抛异常。"""
    msg = HumanMessage(turn_ctx, id=TURN_CTX_ID)
    for i in range(len(window) - 1, -1, -1):
        if isinstance(window[i], HumanMessage):
            return [*window[:i + 1], msg, *window[i + 1:]]
    return [*window, msg]


def _clean_user_window(window: list) -> list:
    """用户主动输入无损清洗：只去控制/零宽字符，不做指令中和（不改语义）。"""
    if not _trust_active():
        return window
    cleaned = []
    for m in window:
        if (isinstance(m, HumanMessage)
                and getattr(m, "id", None) != TURN_CTX_ID
                and isinstance(m.content, str)):
            cleaned.append(HumanMessage(
                content=trust_boundary.strip_control_chars(m.content), id=m.id))
        else:
            cleaned.append(m)
    return cleaned


def _agent_messages(state) -> list:
    """拼装顺序固定:人设+红线 system → 滑窗原文 → 摘要与本轮材料(紧跟用户那句)。

    整条消息列表里**只有一条 SystemMessage**,内容恒为 AGENT_SYSTEM。这不是洁癖:
    上游的 chat template 会把列表里所有 system 消息上提、合并成一个头部块渲染,所以
    「摘要单独放第二条 system」等于把它拼在了 AGENT_SYSTEM 后面,工具 schema 被挤到
    可变内容之后 —— 而 prompt caching 按渲染后的前缀精确匹配,于是整段前缀全 miss。
    实测:无摘要的会话 cache_read=2048,摘要一进 system 就掉到 0。
    摘要因此跟证据一起走用户侧那条消息。

    滑窗=两个锚点切三段(层 1 原文 / 层 2 半压 / 层 3 已进摘要不出现) + trim_messages
    token 兜底;State 全量历史不动,这里只现拼精简版。"""
    window = memory.build_window(state.get("messages", []),
                                 state.get("summary_upto_msg_id") or 0,
                                 state.get("layer1_from_msg_id") or 0)
    window = _clean_user_window(window)
    turn_ctx = _turn_context(state)
    if turn_ctx:
        window = _with_turn_context(window, turn_ctx)
    return [SystemMessage(AGENT_SYSTEM), *window]


def _log_model_context(state, msgs) -> None:
    """验收可观测:把实际发给模型的摘要与滑窗打进日志(log/app.log)。
    摘要本就几十到两百字,打全文;滑窗每条打角色+前 40 字。"""
    # 本轮材料块虽然也是 HumanMessage,但它不是用户说的话,从滑窗里摘出来单独报,
    # 否则「window=N条」会凭空多一条,验收时读不准
    ctx_block = next((m for m in msgs if getattr(m, "id", None) == TURN_CTX_ID), None)
    window = [m for m in msgs
              if not isinstance(m, SystemMessage) and getattr(m, "id", None) != TURN_CTX_ID]
    lines = []
    for m in window:
        text = m.content if isinstance(m.content, str) else ""
        lines.append(f"  [{m.type}] {text[:40]!r}")
    logger.info(
        "model_ctx conv=%s step=%s summary=%r window=%s条 本轮材料=%s tokens≈%s\n%s",
        state.get("conversation_id"), state.get("steps", 0),
        state.get("summary") or "(无)", len(window),
        f"{len(ctx_block.content)}字" if ctx_block else "无",
        memory.count_tokens(msgs), "\n".join(lines),
    )


async def main_agent(state, config=None) -> dict:
    """ReAct 推理步:调模型(带工具),累加 steps 与 token 消耗。
    注:streaming=True 下 ChatOpenAI 默认不回传 usage_metadata;usage 回传已在
    get_chat_model 统一收口(stream_usage=True),这里不再单独 bind。"""
    # create_ticket 已迁入确定性子流程；前置 retrieve_knowledge 已提供证据时
    # 不再重复暴露 query_faq，从机制上阻止知识路二次调 RAG 工具。
    excluded = {"create_ticket"}
    if state.get("evidence"):
        excluded.add("query_faq")
    specs = [
        spec for spec in await registry.get_all_specs()
        if spec.name not in excluded
    ]
    model = get_chat_model(streaming=True).bind_tools([s.tool for s in specs])
    msgs = _agent_messages(state)
    _log_model_context(state, msgs)   # 摘要+滑窗进日志,验收 tail -f 可见
    ai: AIMessage = await model.ainvoke(msgs, config)
    usage = ai.usage_metadata or {}
    used = usage.get("total_tokens", 0)
    # 前缀缓存命中数:system + tools 那段稳定前缀有没有真被复用,只能靠上游报的这个数看。
    # 上游不报就是 0,不代表没命中(得去服务商控制台看),别据此下结论。
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
    logger.info("agent_step conv=%s step=%s input=%s cache_read=%s total=%s",
                state.get("conversation_id"), state.get("steps", 0) + 1,
                usage.get("input_tokens", 0), cached, used)
    return {"messages": [ai],
            "steps": state.get("steps", 0) + 1,
            "tokens_used": state.get("tokens_used", 0) + used}


async def agent_tools(state) -> dict:
    """ReAct 行动步：只执行普通工具；建工单已经迁出通用工具循环。

    submit_refund 已迁入商品级子流程。若旧 checkpoint 或异常模型输出残留
    create_ticket 调用，统一按未确认写操作拒绝并审计，绝不恢复旧建单路径。
    """
    last = state["messages"][-1]
    cid = state.get("conversation_id", 0)
    uid = state.get("user_id", "")
    specs = {s.name: s for s in await registry.get_all_specs()}   # 执行侧同样现拉

    tool_msgs = []
    actions = list(state.get("suggested_actions", []))
    not_owned = False        # 这一轮有没有人报了不属于自己的订单号
    for tc in last.tool_calls:
        if tc["name"] == "create_ticket":
            run = await engine.execute_tool_call(
                tc, cid, specs, confirmed=False, user_id=uid,
                deny_note="建工单已迁入确定性确认流程，本次模型工具调用未执行。")
            tool_msgs.append(run.tool_message)
        elif tc["name"] == "query_warranty" and not await business.owns_order(
                uid, str((tc.get("args") or {}).get("order_id") or "")):
            not_owned = True
            tool_msgs.append(ToolMessage(
                content="未找到可查询保修的订单，请从本人订单中重新选择。",
                tool_call_id=tc["id"], name=tc["name"], status="error"))
        else:
            run = await engine.execute_tool_call(tc, cid, specs, user_id=uid)
            if tc["name"] == "query_order" and not await business.owns_order(
                    uid, str((tc.get("args") or {}).get("order_id") or "")):
                not_owned = True
            if (
                tc["name"] in {"query_order", "query_logistics"}
                and run.status in {"失败", "超时"}
            ):
                actions.append({
                    "type": "transfer_human",
                    "reason_code": "tool_failure",
                    "audit_id": run.audit_id,
                })
            tool_msgs.append(run.tool_message)
    # 拒绝之后给一条出路:把他名下的单亮出来点选,否则他既查不到,也不知道自己的单号是多少
    if not_owned:
        actions.append({"type": "select_order", "orders": await business.list_user_orders(uid)})
    out = {"messages": tool_msgs}
    if actions:
        out["suggested_actions"] = actions
    return out


async def ticket_reply(state) -> dict:
    """建单成功后使用工具返回的凭证答复,避免副作用完成后再调模型失败。"""
    ticket_no = state.get("ticket_no")
    answer = (f"已为您创建工单，工单号是 {ticket_no}，请留意后续联系。"
              if ticket_no else "已为您创建工单，请留意后续联系。")
    out = {
        "answer": answer,
        "ticket_draft": {},
        "ticket_missing_fields": [],
        "ticket_flow_status": "completed",
        "trace": {"route": "ticket_completed"},
    }
    return out


def resolve_answer(state) -> str:
    """最终答复:确定性节点写在 state['answer'];Agent 答复取最后一条 AIMessage 文本。"""
    if state.get("answer"):
        return state["answer"]
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage):
            content = m.content
            if isinstance(content, str):
                return content
            return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


async def log_node(state) -> dict:
    """日志记录:留痕 task/route/trace(可观测地基),并落 MySQL 一条 assistant 消息(审计)。"""
    logger.info(
        "turn conv=%s route=%s resolved=%r trace=%s",
        state.get("conversation_id"), state.get("execution_route"),
        state.get("resolved_query"), state.get("trace", {}),
    )
    answer = resolve_answer(state)
    if state.get("conversation_id"):
        if state.get("run_id"):
            from app.core import handoff_application
            await handoff_application.append_bot_reply(
                state.get("user_id", ""),
                state["conversation_id"],
                answer or "",
                state["run_id"],
                int(state.get("control_version") or 0),
            )
        else:
            await repository.append_message(state["conversation_id"], "assistant",
                                            content=answer or None)
    return {}
