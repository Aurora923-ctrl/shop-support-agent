"""售前导购确定性子图（Presales Shopping Guide）。

链路：过滤条件归一 → 候选检索（真实 MySQL）→ 对比表 → LLM 推荐（过 provenance）
      → 加购确认 interrupt → 确认后写意向单（不支付）。

设计原则（与项目 Workflow + Agent 混合范式一致）：
- 检索/对比/写入确定性，可复现、可审计；仅推荐理由的自然语言组织交给 LLM；
- 推荐文本的商品号/价格/规格必须来自本轮候选，provenance 不通过即重写、降级模板；
- 复用 tools.engine 统一执行通道，继承参数校验、身份注入、超时重试与审计，不造第二套链路。

规格见 docs/设计与计划/specs/2026-11-18-售前导购.md。
"""
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.config import settings
from app.core import llm
from app.core import presales_sql_generator, presales_sql_policy
from app.core import provenance
from app.core import retrieval
from app.db import presales_sql_repository
from app.tools import engine, registry

logger = logging.getLogger(__name__)

RECOMMEND_SYSTEM_PROMPT = (
    "你是电商售前导购。请从给定候选中选择 1 到 2 个商品，并为每个商品选择"
    "确实成立的理由代码。若输入提供了该商品的知识证据（product_knowledge），"
    "可引用属于该商品的 evidence_ids 并用 targeted_advice 给出简短的场景推荐语；"
    "若输入提供了客户跨会话长期画像（user_memory_profile），优先贴合客户偏好并避开其明确禁忌，"
    "但若与本轮 user_request 冲突，一律以本轮 user_request 为准。"
    "不得引用其他商品的证据，也不得在 targeted_advice 中编造价格、规格、库存或保修数字。"
    "如果输入包含 repair_note，必须依据其中的问题重新选择。"
)

_RecommendationReason = Literal[
    "top_ranked", "lowest_price", "longest_warranty", "matches_requested_spec",
]


class _RecommendationChoice(BaseModel):
    product_id: str = Field(description="候选商品编号，必须逐字来自候选列表")
    reason_codes: list[_RecommendationReason] = Field(
        default_factory=list, max_length=4,
        description="只选择事实成立的理由代码；不确定时留空",
    )
    evidence_ids: list[str] = Field(
        default_factory=list, max_length=3,
        description="支撑该商品推荐的知识证据编号（如 K1），必须属于该商品",
    )
    targeted_advice: str = Field(
        default="", max_length=200,
        description="结合候选事实与知识证据给出的简短场景推荐语；不编造数字与规格",
    )


class _RecommendationPlan(BaseModel):
    recommendations: list[_RecommendationChoice] = Field(
        min_length=1, max_length=2,
        description="从候选商品中选择 1 到 2 款，按推荐顺序排列",
    )


_REASON_TEXT = {
    "top_ranked": "综合当前条件排序靠前",
    "lowest_price": "在当前候选中价格最低",
    "longest_warranty": "在当前候选中保修时间最长",
    "matches_requested_spec": "符合您指定的规格",
}

# 受控澄清（2026-11-19 规格 §4.4）：跳过/取消词保守全匹配，不做模糊推断
CLARIFY_SKIP_PATTERN = re.compile(r"^(?:跳过|随便|都行|直接推荐|不用问)[。！! ]*$")
CLARIFY_CANCEL_PATTERN = re.compile(r"^(?:算了|不用了|取消)[。！! ]*$")
CLARIFY_REPLY_TEXT = (
    "想帮您挑得更准：预算大概多少？规格有偏好吗（标准装/家庭装/试用装）？"
    "也可以说'直接推荐'，我按现有条件先找。"
)

def is_clarify_skip(text: str) -> bool:
    return bool(CLARIFY_SKIP_PATTERN.fullmatch((text or "").strip()))


def is_clarify_cancel(text: str) -> bool:
    return bool(CLARIFY_CANCEL_PATTERN.fullmatch((text or "").strip()))


def _clarify_text(state: dict) -> str:
    """跳过/取消词取用户原话：上下文路由可能补全原句，改写文本全匹配必失效。
    无消息载体（纯函数单测）时回落 resolved_query。"""
    for msg in reversed(state.get("messages") or []):
        if isinstance(msg, HumanMessage):
            return (msg.content or "").strip()
    return (state.get("resolved_query") or "").strip()


# ---------------- 内部辅助 ----------------

async def _call_tool(name: str, args: dict, conversation_id: int,
                     specs: dict, user_id: str, call_id: str):
    """经统一执行引擎调用工具，并尝试把 JSON 结果解析成 dict。"""
    run = await engine.execute_tool_call(
        {"name": name, "args": args, "id": call_id},
        conversation_id, specs, user_id=user_id)
    payload = None
    try:
        parsed = json.loads(run.tool_message.content)
        if isinstance(parsed, dict):
            payload = parsed
    except (json.JSONDecodeError, ValueError):
        payload = None
    return run, payload


# ---------------- 对比与推荐（纯函数 + 一次 LLM） ----------------

def render_comparison(candidates: list[dict]) -> str:
    """候选事实 → 固定对比文本；字段缺失显示"暂无"，不臆造。"""
    lines = ["为您找到以下候选："]
    for c in candidates:
        lines.append(
            f"- {c.get('product_id')} {c.get('product_name')}（{c.get('spec') or '暂无'}）"
            f"：¥{float(c.get('price', 0)):.2f}，库存 {c.get('stock', 0)}，"
            f"保修 {c.get('warranty_months', 0)} 个月"
        )
    return "\n".join(lines)


def _template_recommendation(candidates: list[dict]) -> str:
    """provenance 反复不通过或 LLM 故障时的确定性兜底推荐。"""
    if not candidates:
        return "暂时没有足够依据做推荐，建议您咨询人工客服。"
    cheapest = min(candidates, key=lambda c: float(c.get("price", 0)))
    return (
        f"综合现有信息，性价比优先可以考虑 {cheapest.get('product_id')} "
        f"{cheapest.get('product_name')}（{cheapest.get('spec')}），"
        f"价格 ¥{float(cheapest.get('price', 0)):.2f}。最终选择请以您的实际需求为准。"
    )


async def _call_recommendation_model(inputs: dict) -> _RecommendationPlan:
    """模型只选择候选和理由代码；商品事实由服务端渲染。"""
    model = llm.structured(_RecommendationPlan, temperature=0)
    messages = [
        SystemMessage(content=RECOMMEND_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(inputs, ensure_ascii=False)),
    ]
    return await model.ainvoke(messages)


def _render_recommendation(plan: _RecommendationPlan,
                           candidates: list[dict],
                           kb_evidence_by_id: dict[str, dict] | None = None) -> str:
    """只从选中商品的同一条候选记录渲染商品事实、已验证理由与绑定知识引用。"""
    by_id = {str(c.get("product_id")): c for c in candidates if c.get("product_id")}
    ev_map = kb_evidence_by_id or {}
    lines = []
    cited_ids: list[str] = []
    for choice in plan.recommendations:
        product = by_id[choice.product_id]
        facts = (
            f"{product.get('product_id')} {product.get('product_name')}"
            f"（{product.get('spec') or '规格暂无'}），"
            f"价格 ¥{float(product.get('price', 0)):.2f}"
        )
        reasons = [_REASON_TEXT[code] for code in choice.reason_codes]
        line = f"推荐考虑 {facts}"
        if reasons:
            line += "；" + "、".join(reasons)
        advice = str(getattr(choice, "targeted_advice", "") or "").strip()
        eids = [str(eid) for eid in (getattr(choice, "evidence_ids", []) or []) if str(eid) in ev_map]
        if advice:
            cite_tags = "".join(f"[{eid}]" for eid in eids)
            line += f"（{advice}{cite_tags}）"
        elif eids:
            line += "".join(f"[{eid}]" for eid in eids)
        for eid in eids:
            if eid not in cited_ids:
                cited_ids.append(eid)
        lines.append(line)
    body = "；".join(lines) + "。最终选择请以您的实际需求为准。"
    if cited_ids:
        refs = [
            f"- [{eid}] {ev_map[eid].get('section_path') or '商品说明'}：{ev_map[eid].get('question') or ev_map[eid].get('snippet', '')[:60]}"
            for eid in cited_ids
        ]
        body += "\n\n参考依据：\n" + "\n".join(refs)
    return body


async def _generate_recommendation(state: dict, candidates: list[dict],
                                   kb_evidence: dict | None = None) -> str:
    """LLM 仅选择候选、理由与绑定证据；双层来源/文本校验失败即重试，超限降级模板。"""
    if not candidates:
        return _template_recommendation(candidates)
    ev = kb_evidence or {}
    by_id = ev.get("by_id") or {}
    by_product = ev.get("by_product") or {}
    inputs = {
        "user_request": state.get("resolved_query", ""),
        "requested_spec": (state.get("entities") or {}).get("spec") or "",
        "candidates": json.dumps(candidates, ensure_ascii=False),
    }
    if by_product:
        inputs["product_knowledge"] = json.dumps(by_product, ensure_ascii=False)
    profile = (state.get("user_memory_profile") or "").strip()
    if profile:
        inputs["user_memory_profile"] = profile
    repair_note = ""
    for attempt in range(2):
        try:
            plan = await _call_recommendation_model({**inputs, "repair_note": repair_note})
        except Exception as exc:  # 网关/模型故障不致命，降级模板
            logger.warning("推荐生成失败，降级模板：%s", exc)
            break
        violations = provenance.validate_plan(
            plan, candidates, requested_spec=inputs["requested_spec"],
            kb_evidence_by_id=by_id)
        if not violations:
            rendered = _render_recommendation(plan, candidates, kb_evidence_by_id=by_id)
            text_violations = provenance.validate_recommendation(rendered, candidates)
            if not text_violations:
                return rendered
            violations = text_violations
        logger.info("provenance 第 %s 次拦截：%s", attempt + 1, violations)
        repair_note = provenance.repair_hint(violations)
    return _template_recommendation(candidates)


# ---------------- 图节点 ----------------

_TERMINAL_RESET_STATUSES = frozenset({
    "cancelled", "completed", "failed", "unavailable", "query_invalid", "search_failed",
})
_TOPIC_RESET_RE = re.compile(r"(?:换个|换一[款个]|重新找|重新推荐|另外|再看看|改看|不看.*了)")
_CATEGORY_NOUNS = (
    "猫砂盆", "猫粮", "猫爬架", "猫抓板", "猫窝", "摄像头",
    "喂食器", "饮水机", "加热垫", "猫玩具", "航空箱", "项圈",
)


def _is_topic_switch(previous: list[str], current: str) -> bool:
    if not previous or not current:
        return False
    if _TOPIC_RESET_RE.search(current):
        return True
    prev_text = " ".join(previous)
    return any(noun in current and noun not in prev_text for noun in _CATEGORY_NOUNS)


def _presales_sql_context(state: dict) -> tuple[list[str], str | None, bool]:
    """Build a bounded context only from explicit user turns in this business flow."""
    previous = state.get("presales_query_context") or []
    clarification = str(state.get("presales_sql_clarification") or "")
    flow_status = str(state.get("presales_flow_status") or "idle")
    reset_clarify = False
    if (state.get("presales_sql_status") == "needs_clarification"
            and clarification.startswith("条件较多，当前无法确保完整保留")):
        # The prior request explicitly asked for a complete restatement because
        # the stored hard constraints could not fit the context budget. Do not
        # silently carry or truncate that oversized history into the new query.
        previous = []
        reset_clarify = True
    if not isinstance(previous, list) or any(not isinstance(item, str) for item in previous):
        return [], "售前历史条件无法安全恢复，请重新描述完整需求。", True
    current = _clarify_text(state).strip()
    if flow_status == "awaiting_preferences":
        if is_clarify_cancel(current):
            return list(previous), "__cancel__", False
        if is_clarify_skip(current):
            current = ""
    elif flow_status in _TERMINAL_RESET_STATUSES:
        previous = []
        reset_clarify = True
    elif flow_status in {"recommended", "no_candidate"} and _is_topic_switch(previous, current):
        previous = []
        reset_clarify = True
    elif flow_status == "idle" and not previous:
        reset_clarify = True
    turns = list(previous)
    if current:
        turns.append(current)
    turns = turns[-3:]
    if not turns:
        return [], "请说明您想筛选、对比或统计哪些商品。", reset_clarify
    if sum(len(turn) for turn in turns) > 6000:
        return turns, "条件较多，当前无法确保完整保留，请用一条消息重述全部筛选条件。", reset_clarify
    return turns, None, reset_clarify


def _render_sql_question(turns: list[str]) -> str:
    return "\n".join(f"用户第{index}轮原话：{turn}" for index, turn in enumerate(turns, 1))


async def _execute_text_to_sql(state: dict) -> dict:
    """Generate, validate, cost-check, execute, and shape a single catalog query."""
    started = time.monotonic()
    request_id = str(uuid.uuid4())
    turns = list(state.get("presales_query_context") or [])
    generated = None
    validated = None
    payload = None
    error_code = None
    initial_error_code = ""
    repair_attempted = False
    repair_succeeded = False
    status = "failed"
    clarification = ""
    question_text = _render_sql_question(turns)
    try:
        generated = await presales_sql_generator.generate_sql(question_text)
        if generated.status == "needs_clarification":
            if int(state.get("presales_clarify_count") or 0) >= settings.presales_clarify_max_rounds:
                error_code = "clarification_limit"
            else:
                status = "needs_clarification"
                clarification = generated.clarification or "请补充商品类型或筛选条件。"
        elif generated.status == "timeout":
            status, error_code = "timeout", generated.error_code or "generation_timeout"
        elif generated.status != "candidate":
            status, error_code = "failed", generated.error_code or "generation_error"
        else:
            try:
                validated = presales_sql_policy.validate_and_compile(
                    generated.sql,
                    schema_version=settings.presales_sql_schema_version,
                    policy_version=settings.presales_sql_policy_version,
                )
            except presales_sql_policy.SQLRejected as exc:
                initial_error_code = str(exc)
                if (settings.presales_sql_self_repair_enabled
                        and presales_sql_policy.is_repairable(initial_error_code)):
                    repair_attempted = True
                    repaired = await presales_sql_generator.repair_sql(
                        question_text,
                        generated.sql,
                        initial_error_code,
                        presales_sql_policy.repair_hint(initial_error_code),
                    )
                    if repaired.status == "timeout":
                        status, error_code = "timeout", repaired.error_code or "repair_timeout"
                    elif repaired.status != "candidate":
                        status, error_code = "rejected", initial_error_code
                    else:
                        try:
                            validated = presales_sql_policy.validate_and_compile(
                                repaired.sql,
                                schema_version=settings.presales_sql_schema_version,
                                policy_version=settings.presales_sql_policy_version,
                            )
                            repair_succeeded = True
                        except presales_sql_policy.SQLRejected as exc2:
                            status, error_code = "rejected", str(exc2)
                else:
                    status, error_code = "rejected", initial_error_code
            if validated is not None:
                payload = await presales_sql_repository.execute_validated(validated)
                status = "ready" if (
                    payload["kind"] == "aggregate" and payload["matched_count"] > 0
                    or payload["kind"] == "products" and payload["candidates"]
                ) else "empty"
    except presales_sql_repository.PresalesSQLRejected as exc:
        status, error_code = "rejected", str(exc)
    except presales_sql_repository.PresalesSQLUnavailable as exc:
        status = "timeout" if str(exc) == "db_timeout" else "failed"
        error_code = str(exc)
    except Exception as exc:
        logger.warning("售前 Text-to-SQL 请求失败，类型=%s", type(exc).__name__)
        status, error_code = "failed", "internal_error"

    duration_ms = int((time.monotonic() - started) * 1000)
    result_kind = validated.result_kind if validated else ""
    fingerprint = validated.sql_fingerprint if validated else ""
    parameter_count = 0
    parameter_types = ""
    if validated:
        parameter_values = list(validated.parameters.values())
        parameter_count = len(parameter_values)
        parameter_types = ",".join(sorted({type(value).__name__
                                             for value in parameter_values}))
    result_count = 0
    result_bytes = 0
    query_evidence = None
    if payload:
        result_count = (len(payload.get("candidates") or [])
                        if payload.get("kind") == "products"
                        else int(payload.get("matched_count") or 0))
        result_bytes = len(json.dumps(
            payload, ensure_ascii=False, default=str,
            separators=(",", ":")).encode("utf-8"))
    if validated and payload is not None:
        query_evidence = {
            "request_id": request_id,
            "sql_fingerprint": fingerprint,
            "query_time": datetime.now(timezone.utc).isoformat(),
            "source": "presales_readonly_views",
            "schema_version": settings.presales_sql_schema_version,
            "policy_version": settings.presales_sql_policy_version,
            **presales_sql_policy.build_query_evidence(validated),
        }
    was_executed = payload is not None
    vocab_injected = bool(
        settings.presales_sql_vocab_enabled
        and presales_sql_generator.get_cached_vocabulary()
    )
    try:
        await engine.audit_internal_event(
            int(state.get("conversation_id") or 0), request_id,
            "presales_text_to_sql",
            {
                "schema_version": settings.presales_sql_schema_version,
                "policy_version": settings.presales_sql_policy_version,
                "sql_fingerprint": fingerprint,
                "result_kind": result_kind,
                "executed": payload is not None,
                "generator_version": presales_sql_generator.GENERATOR_VERSION,
                "prompt_version": presales_sql_generator.PROMPT_VERSION,
                "model": settings.chat_model,
                "parameter_count": parameter_count,
                "parameter_types": parameter_types,
                "result_count": result_count,
                "result_bytes": result_bytes,
                "vocab_injected": vocab_injected,
                "repair_attempted": repair_attempted,
                "repair_succeeded": repair_succeeded,
                "initial_error_code": initial_error_code,
            },
            f"status={status};kind={result_kind or '-'}",
            {"ready": "成功", "empty": "成功", "needs_clarification": "澄清",
             "rejected": "校验拦下", "timeout": "超时", "failed": "失败"}.get(status, "失败"),
            error_code,
            duration_ms,
        )
    except Exception as exc:
        logger.warning("售前 Text-to-SQL 审计写入失败，类型=%s", type(exc).__name__)
        # Do not disclose a successful query result when its required audit
        # event could not be persisted.
        status, error_code, payload = "failed", "audit_unavailable", None

    common = {
        "presales_query_context": turns,
        "presales_sql_status": status,
        "presales_sql_result_kind": result_kind,
        "presales_sql_sort": ([{"field": field, "order": order}
                               for field, order in validated.sort] if validated else []),
        "presales_sql_has_explicit_sort": bool(validated.has_explicit_sort) if validated else False,
        "presales_sql_clarification": clarification,
        "presales_sql_aggregate": {},
        "trace": {"presales_text_to_sql": {
            "request_id": request_id,
            "status": status,
            "error_code": error_code,
            "result_kind": result_kind,
            "sql_fingerprint": fingerprint,
            "duration_ms": duration_ms,
            "schema_version": settings.presales_sql_schema_version,
            "policy_version": settings.presales_sql_policy_version,
            "executed": was_executed,
            "vocab_injected": vocab_injected,
            "repair_attempted": repair_attempted,
            "repair_succeeded": repair_succeeded,
            "initial_error_code": initial_error_code,
        }},
    }
    if status == "needs_clarification":
        return {**common, "presales_flow_status": "filters_ready",
                "presales_parse_status": "needs_clarification"}
    if status in {"rejected", "failed", "timeout"}:
        return {**common, "presales_flow_status": "query_invalid",
                "presales_parse_status": "failed",
                "presales_sql_error_code": error_code or status,
                "presales_candidates": []}
    if result_kind == "products":
        candidates = payload.get("candidates") or []
        return {**common, "presales_candidates": candidates,
                "presales_flow_status": "candidates_ready",
                "presales_parse_status": "ready",
                "presales_query_evidence": query_evidence}
    return {**common, "presales_flow_status": "aggregate_ready",
            "presales_parse_status": "ready",
            "presales_sql_aggregate": {
                "fn": payload["aggregate_fn"], "field": payload["aggregate_field"],
                "count": payload["matched_count"], "value": payload["metric_value"],
            },
            "presales_query_evidence": query_evidence}


async def prepare_presales_query(state, config=None) -> dict:
    """售前咨询流入口：处理点名对比 ID 或准备 Text-to-SQL 多轮上下文。"""
    entities = state.get("entities") or {}
    product_ids = entities.get("product_ids")
    if product_ids:
        if (not isinstance(product_ids, list) or not product_ids
                or len(product_ids) > settings.presales_max_candidates
                or any(not isinstance(pid, str)
                       or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", pid)
                       for pid in product_ids)):
            return {
                "presales_flow_status": "query_invalid",
                "presales_parse_status": "failed",
                "presales_fixed_ids": [],
                "presales_candidates": [],
                "trace": {"presales_compare_lookup": "invalid_product_ids"},
            }
        return {
            "presales_flow_status": "filters_ready",
            "presales_parse_status": "ready",
            "presales_fixed_ids": list(dict.fromkeys(product_ids)),
            "presales_query_context": [],
            "presales_clarify_count": 0,
            "presales_candidates": [],
            "trace": {"presales_compare_lookup": "fixed_ids"},
        }

    turns, context_error, reset_clarify = _presales_sql_context(state)
    if context_error == "__cancel__":
        return {
            "presales_flow_status": "cancelled",
            "presales_query_context": turns,
            "presales_sql_status": "",
            "presales_candidates": [],
            "trace": {"presales_clarify": "cancelled"},
        }
    if context_error:
        out = {
            "presales_flow_status": "filters_ready",
            "presales_parse_status": "needs_clarification",
            "presales_fixed_ids": [],
            "presales_query_context": turns,
            "presales_sql_status": "needs_clarification",
            "presales_sql_clarification": context_error,
            "presales_candidates": [],
            "trace": {"presales_text_to_sql": {
                "status": "needs_clarification", "reason": "context_insufficient"}},
        }
        if reset_clarify:
            out["presales_clarify_count"] = 0
        return out
    out = {
        "presales_flow_status": "filters_ready",
        "presales_parse_status": "ready",
        "presales_fixed_ids": [],
        "presales_query_context": turns,
        "presales_sql_status": "candidate",
        "presales_candidates": [],
        "trace": {"presales_parse": {"status": "text_to_sql"}},
    }
    if reset_clarify:
        out["presales_clarify_count"] = 0
    return out


async def presales_clarify_reply(state, config=None) -> dict:
    """一轮至多两问的固定澄清话术；普通对话轮，不用 interrupt、不产生挂起卡。"""
    return {
        "answer": (state.get("presales_sql_clarification")
                   or CLARIFY_REPLY_TEXT),
        "presales_flow_status": "awaiting_preferences",
        "presales_clarify_count": int(state.get("presales_clarify_count") or 0) + 1,
        "trace": {"presales_clarify": "asked"},
    }


async def presales_clarify_cancelled_reply(state, config=None) -> dict:
    return {
        "answer": "好的，先不打扰您，需要推荐时再告诉我。",
        "presales_flow_status": "cancelled",
        "trace": {"presales_clarify": "cancelled_reply"},
    }


# ---------------- 只读聚合（P2，模板答复，不经过 LLM） ----------------

_AGG_FIELD_LABEL = {
    "price": ("价格", "¥{:.2f}"),
    "warranty_months": ("保修月数", "{:.0f} 个月"),
    "stock": ("库存", "{:.0f} 件"),
}
_AGG_FN_LABEL = {"avg": "平均", "min": "最低", "max": "最高"}


async def presales_aggregate_reply(state, config=None) -> dict:
    """将已校验的统计结果转换成固定话术。"""
    aggregate = state.get("presales_sql_aggregate") or {}
    fn = aggregate.get("fn")
    field = aggregate.get("field")
    count = int(aggregate.get("count") or 0)
    value = aggregate.get("value")
    if fn == "count":
        answer = f"符合您条件的在售商品共 {count} 款。"
    elif count <= 0 or value is None:
        answer = "没有找到符合您条件的在售商品，暂时没有可计算的统计值。"
    elif fn in _AGG_FN_LABEL and field in _AGG_FIELD_LABEL:
        label, fmt = _AGG_FIELD_LABEL[field]
        answer = (f"符合您条件的在售商品共 {count} 款，"
                  f"{_AGG_FN_LABEL[fn]}{label}为 {fmt.format(float(value))}。")
    else:
        return await presales_query_failed_reply(state, config)
    return {
        "answer": answer,
        "presales_flow_status": "recommended" if count else "no_candidate",
        "trace": {"presales_aggregate": {
            "ok": True, "fn": fn, "field": field, "count": count,
            "source": "text_to_sql"}},
    }


async def search_candidates(state, config=None) -> dict:
    """执行唯一目录查询链路；点名对比按服务端确认的商品 ID 回查事实。"""
    product_ids = state.get("presales_fixed_ids") or []
    if not product_ids:
        return await _execute_text_to_sql(state)
    try:
        candidates = await presales_sql_repository.load_products_by_ids(product_ids)
    except Exception as exc:
        logger.warning("售前固定商品事实回查失败，类型=%s", type(exc).__name__)
        return {"presales_candidates": [], "presales_flow_status": "search_failed",
                "trace": {"presales_compare_lookup": {"ok": False}}}
    if len(candidates) != len(set(product_ids)):
        return {"presales_candidates": [], "presales_flow_status": "search_failed",
                "trace": {"presales_compare_lookup": {"ok": False, "reason": "fact_mismatch"}}}
    return {"presales_candidates": candidates,
            "presales_flow_status": "candidates_ready",
            "trace": {"presales_compare_lookup": {"ok": True, "count": len(candidates)}}}


def _extract_profile_constraints(profile_text: str, current_query: str) -> list[str]:
    """从格式化长期画像中提取明确禁忌词（本轮用户主动提及则以本轮为准，不降权）。"""
    if not profile_text:
        return []
    tokens: list[str] = []
    for line in profile_text.splitlines():
        if "[明确禁忌/约束]" not in line and "excluded_" not in line:
            continue
        _, _, val = line.partition(":")
        val = val.strip()
        if not val:
            continue
        for seg in re.split(r"[,，、/\s（(）)]+", val):
            seg = seg.strip()
            if len(seg) >= 2 and seg not in (current_query or ""):
                tokens.append(seg)
    return tokens


def rank_candidates(state: dict, candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """确定性偏好加权重排（规格 §4.5）：同输入同输出，分数可审计。

    用户显式排序优先于启发式；开关关闭或无候选时原样返回。
    只改顺序不改事实，provenance 约束不受影响。
    """
    if not settings.presales_rank_enabled or not candidates:
        return candidates, []
    if state.get("presales_sql_has_explicit_sort"):
        return candidates, []
    weights = [
        max(0.0, float(settings.presales_rank_weight_price)),
        max(0.0, float(settings.presales_rank_weight_spec)),
        max(0.0, float(settings.presales_rank_weight_warranty)),
        max(0.0, float(settings.presales_rank_weight_stock)),
    ]
    total_weight = sum(weights) or 1.0
    weights = [w / total_weight for w in weights]
    prices = [float(c.get("price", 0)) for c in candidates]
    price_min, price_max = min(prices), max(prices)
    warranty_max = max((float(c.get("warranty_months", 0)) for c in candidates), default=0)
    spec_pref = (state.get("entities") or {}).get("spec")
    constraints = _extract_profile_constraints(
        str(state.get("user_memory_profile") or ""),
        str(state.get("resolved_query") or ""),
    )
    scored = []
    for candidate, price in zip(candidates, prices):
        price_score = 1.0 if price_max == price_min else 1.0 - (price - price_min) / (price_max - price_min)
        spec_score = (1.0 if candidate.get("spec") == spec_pref else 0.0) if spec_pref else 0.5
        warranty_score = float(candidate.get("warranty_months", 0)) / warranty_max if warranty_max else 0.0
        stock_score = min(float(candidate.get("stock", 0)), 50.0) / 50.0
        text_blob = f"{candidate.get('product_name') or ''} {candidate.get('spec') or ''}"
        constraint_penalty = 1.0 if any(tok in text_blob for tok in constraints) else 0.0
        score = (weights[0] * price_score + weights[1] * spec_score
                 + weights[2] * warranty_score + weights[3] * stock_score
                 - constraint_penalty)
        scored.append({
            "product_id": candidate.get("product_id"),
            "price_score": round(price_score, 4),
            "spec_score": round(spec_score, 4),
            "warranty_score": round(warranty_score, 4),
            "stock_score": round(stock_score, 4),
            "constraint_penalty": round(constraint_penalty, 4),
            "score": round(score, 4),
        })
    order = sorted(range(len(candidates)),
                   key=lambda i: (-scored[i]["score"], prices[i],
                                  candidates[i].get("product_id") or ""))
    return [candidates[i] for i in order], [scored[i] for i in order]


async def recommend_reply(state, config=None) -> dict:
    """对比表（确定性）+ 定向知识补齐 + 事实锚定推荐理由（LLM 过 provenance），纯咨询出口。"""
    candidates = state.get("presales_candidates") or []
    ranked, scores = rank_candidates(state, candidates)
    comparison = render_comparison(ranked)
    kb_evidence: dict = {"by_product": {}, "by_id": {}, "citations": [], "degraded": False}
    if settings.presales_kb_enrichment_enabled and ranked:
        user_query = _clarify_text(state) or str(state.get("resolved_query") or "")
        try:
            kb_evidence = await retrieval.search_product_knowledge(user_query, ranked)
        except Exception as exc:
            logger.warning("售前候选知识补齐降级：%s", type(exc).__name__)
            kb_evidence = {"by_product": {}, "by_id": {}, "citations": [], "degraded": True}
    recommendation = (
        await _generate_recommendation(state, ranked, kb_evidence=kb_evidence)
        if kb_evidence.get("by_product")
        else await _generate_recommendation(state, ranked)
    )
    kb_citations = kb_evidence.get("citations") or []
    recommended_ids = [
        str(c["product_id"]) for c in ranked
        if c.get("product_id") and str(c["product_id"]) in recommendation
    ]
    if not recommended_ids and ranked and ranked[0].get("product_id"):
        recommended_ids = [str(ranked[0]["product_id"])]
    return {
        "answer": comparison + "\n\n" + recommendation,
        "presales_flow_status": "recommended",
        "presales_candidates": ranked,
        "presales_rank_scores": scores,
        "presales_kb_citations": kb_citations,
        "suggested_actions": [
            {
                "type": "add_to_cart",
                "reason_code": "presales_recommend_done",
                "product_ids": recommended_ids,
            }],
        "trace": {"presales_recommend": {
            "candidates": len(ranked),
            "ranked": bool(scores),
            "kb_enrichment": {
                "enabled": settings.presales_kb_enrichment_enabled,
                "hits": len(kb_citations),
                "degraded": bool(kb_evidence.get("degraded")),
            },
        }},
    }


async def _record_presales_gap(state: dict, source: str, reason: str) -> None:
    """将售前零候选或策略拦截问题写入低置信问题池，驱动选品与词表数据飞轮。"""
    cid = state.get("conversation_id")
    raw = _clarify_text(state) or str(state.get("resolved_query") or "")
    if not cid or not raw.strip():
        return
    try:
        from app.db import repository
        await repository.insert_low_confidence(int(cid), raw.strip(), source, reason)
    except Exception as exc:
        logger.debug("售前问题落低置信池跳过：%s", type(exc).__name__)


async def no_candidate_reply(state, config=None) -> dict:
    turns = state.get("presales_query_context") or []
    await _record_presales_gap(
        state,
        "presales_no_candidate",
        f"turns={json.dumps(turns, ensure_ascii=False)}",
    )
    return {
        "answer": "没有找到符合您条件的在售商品，暂时不敢乱推荐，您可以放宽条件再试试，或转接人工客服。",
        "presales_flow_status": "no_candidate",
        "suggested_actions": [
            {"type": "transfer_human", "reason_code": "presales_no_candidate"}],
        "trace": {"presales": "no_candidate"},
    }


async def presales_query_failed_reply(state, config=None) -> dict:
    """不要把解析或数据库失败伪装成“没有商品”。"""
    if state.get("presales_sql_status") == "needs_clarification":
        answer = state.get("presales_sql_clarification") or "请补充商品类型或筛选条件。"
    else:
        await _record_presales_gap(
            state,
            "presales_query_rejected",
            f"status={state.get('presales_sql_status') or 'failed'} "
            f"code={state.get('presales_sql_error_code') or ''}".strip(),
        )
        answer = "这次商品条件没有通过校验或查询暂时不可用，我没有放宽条件继续推荐。请调整条件后再试。"
    return {
        "answer": answer,
        "presales_flow_status": "query_invalid",
        "trace": {"presales": "query_failed"},
    }


_CN_NUMS = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_ORDINAL_STRIP_RE = re.compile(r"第\s*(?:[一二三四五六七八九十]+|\d+)\s*[款个件位]")
_ORDINAL_RE = re.compile(r"第\s*([一二三四五]|\d+)\s*[款个件位]")
_QTY_UNIT_RE = re.compile(r"([一二两三四五六七八九十]|\d+)\s*(?:个|件|份|套|台|只|袋|盒|瓶)")
_QTY_VERB_RE = re.compile(r"(?:加|买|来|要)\s*([一二两三四五六七八九十]|\d+)")


def _parse_cn_or_digit(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return _CN_NUMS.get(token)


def _extract_cart_quantity(state: dict, text: str) -> int:
    raw_qty = (state.get("entities") or {}).get("cart_quantity")
    if isinstance(raw_qty, int) and not isinstance(raw_qty, bool) and 1 <= raw_qty <= 99:
        return raw_qty
    stripped = _ORDINAL_STRIP_RE.sub("", text or "")
    for pattern in (_QTY_UNIT_RE, _QTY_VERB_RE):
        match = pattern.search(stripped)
        if match:
            val = _parse_cn_or_digit(match.group(1))
            if val is not None and 1 <= val <= 99:
                return val
    return 1


async def prepare_cart_selection(state, config=None) -> dict:
    """加购支路唯一入口：选品指代消解 + 数量提取 + 权威商品事实回查，彻底绕开推荐模型。"""
    entities = state.get("entities") or {}
    user_text = _clarify_text(state)
    quantity = _extract_cart_quantity(state, user_text)
    candidates = state.get("presales_candidates") or []

    explicit_ids = entities.get("product_ids")
    selected_ids: list[str] = []
    if explicit_ids:
        if (not isinstance(explicit_ids, list)
                or len(explicit_ids) > settings.presales_max_candidates
                or any(not isinstance(pid, str)
                       or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", pid)
                       for pid in explicit_ids)):
            return {
                "presales_flow_status": "need_selection",
                "cart_selected_items": [],
                "answer": "商品编号格式有误，请重新确认要加购的商品编号。",
                "trace": {"presales_cart_selection": "invalid_product_ids"},
            }
        selected_ids = list(dict.fromkeys(explicit_ids))
    elif candidates:
        ord_match = _ORDINAL_RE.search(user_text)
        if ord_match:
            idx = _parse_cn_or_digit(ord_match.group(1))
            if idx is None or idx < 1 or idx > len(candidates):
                return {
                    "presales_flow_status": "need_selection",
                    "cart_selected_items": [],
                    "answer": f"上一轮共有 {len(candidates)} 款候选商品，没有第 {ord_match.group(1)} 款，请重新确认要加购哪款。",
                    "trace": {"presales_cart_selection": "ordinal_out_of_range"},
                }
            selected_ids = [str(candidates[idx - 1]["product_id"])]
        elif "最后" in user_text:
            selected_ids = [str(candidates[-1]["product_id"])]
        elif len(candidates) == 1 or any(kw in user_text for kw in ("全部", "全加", "都要", "都加")):
            selected_ids = [str(c["product_id"]) for c in candidates if c.get("product_id")]
        else:
            return {
                "presales_flow_status": "need_selection",
                "cart_selected_items": [],
                "answer": (
                    f"上一轮共有 {len(candidates)} 款候选商品，请告诉我具体要加购第几款"
                    "或商品编号（例如「把第一款加入购物车」）。"
                ),
                "trace": {"presales_cart_selection": "ambiguous_multi_candidates"},
            }

    if not selected_ids:
        return {
            "presales_flow_status": "need_selection",
            "cart_selected_items": [],
            "answer": "请先告诉我您想加购哪款商品（可以说商品编号，或先让我帮您筛选推荐几款）。",
            "trace": {"presales_cart_selection": "empty"},
        }

    try:
        facts = await presales_sql_repository.load_products_by_ids(selected_ids)
    except Exception as exc:
        logger.warning("售前加购商品事实回查失败，类型=%s", type(exc).__name__)
        return {
            "presales_flow_status": "search_failed",
            "cart_selected_items": [],
            "answer": "商品信息暂时无法核对，暂未加入购物车，请稍后再试。",
            "trace": {"presales_cart_selection": "lookup_failed"},
        }
    if len(facts) != len(set(selected_ids)):
        return {
            "presales_flow_status": "search_failed",
            "cart_selected_items": [],
            "answer": "部分商品当前不可加购或已下架，请重新确认商品后再试。",
            "trace": {"presales_cart_selection": "fact_mismatch"},
        }
    selected_items = [{"product_id": pid, "quantity": quantity} for pid in selected_ids]
    return {
        "presales_candidates": facts,
        "cart_selected_items": selected_items,
        "presales_flow_status": "selection_ready",
        "trace": {"presales_cart_selection": {
            "product_ids": selected_ids, "quantity": quantity}},
    }


async def cart_selection_reply(state, config=None) -> dict:
    """选品无法确定或回查失败时的确定性答复。"""
    answer = state.get("answer") or "请先告诉我您想加购哪款商品。"
    return {
        "answer": answer,
        "trace": {"presales": "cart_selection_reply"},
    }


async def prepare_cart_confirmation(state, config=None) -> dict:
    """读取候选及现有草稿，生成要写入 checkpoint 的完整确认快照。"""
    items = list(state.get("cart_selected_items") or [])
    if not items:
        candidates = state.get("presales_candidates") or []
        items = [{"product_id": c.get("product_id"), "quantity": 1} for c in candidates]
    from app.db import cart_repository

    preview_result = await cart_repository.preview_cart(state.get("user_id", ""), items)
    preview = preview_result["preview"]
    if preview_result["status"] == "unavailable":
        return {
            "cart_draft": preview,
            "presales_flow_status": "unavailable",
            "cart_validation_status": "unavailable",
        }
    return {
        "cart_draft": preview,
        "presales_flow_status": "awaiting_confirmation",
        "cart_validation_status": "ready",
    }


async def confirm_cart(state, config=None) -> dict:
    """只确认 checkpoint 中已保存的快照；resume 时绝不重新查价覆盖快照。"""
    preview = dict(state.get("cart_draft") or {})
    if state.get("cart_price_changed"):
        preview["notice"] = "商品价格或草稿金额已变化，请核对更新后的金额后重新确认。"
    decision = interrupt({"type": "confirm_cart", "preview": preview})
    valid = isinstance(decision, dict) and isinstance(decision.get("confirmed"), bool)
    confirmed = valid and decision.get("confirmed") is True
    return {
        "cart_draft": preview if confirmed else {},
        "presales_flow_status": "executing" if confirmed else "cancelled",
        "cart_validation_status": "",
        "cart_price_changed": False,
        "trace": {"cart_confirmation": {"valid": valid, "confirmed": confirmed}},
    }


async def execute_cart(state, config=None) -> dict:
    """确认后经引擎写意向单；身份与幂等键服务端注入，结果不回模型。"""
    conversation_id = int(state.get("conversation_id") or 0)
    user_id = state.get("user_id", "")
    preview = state.get("cart_draft") or {}
    items = list(state.get("cart_selected_items") or [])
    if not items:
        items = [
            {"product_id": c.get("product_id"), "quantity": 1}
            for c in (state.get("presales_candidates") or [])
        ]
    idempotency_key = f"cart:{conversation_id}:{state.get('current_message_id')}"
    specs = {s.name: s for s in await registry.get_all_specs()}
    run = await engine.execute_tool_call(
        {"name": "save_cart_draft", "args": {
            "items": items, "expected_preview": preview,
        }, "id": "ps-cart"},
        conversation_id, specs, confirmed=True, user_id=user_id,
        idempotency_key=idempotency_key,
    )
    payload = None
    cart_no = ""
    if run.ok:
        try:
            payload = json.loads(run.tool_message.content)
            cart_no = str(payload.get("cart_no") or "")
        except (json.JSONDecodeError, TypeError):
            payload = None
    result = str((payload or {}).get("result") or "")
    if run.ok and result == "reconfirm":
        return {
            "cart_created": False,
            "cart_draft": payload.get("preview") or preview,
            "presales_flow_status": "awaiting_confirmation",
            "cart_validation_status": "reconfirm",
            "cart_price_changed": True,
            "trace": {"cart_execute": {"status": "reconfirm", "success": False}},
        }
    if run.ok and result == "unavailable":
        return {
            "cart_created": False,
            "cart_draft": payload.get("preview") or preview,
            "presales_flow_status": "unavailable",
            "cart_validation_status": "unavailable",
            "trace": {"cart_execute": {"status": "unavailable", "success": False}},
        }
    success = bool(run.ok and cart_no)
    return {
        "cart_created": success,
        "cart_no": cart_no,
        "cart_draft": payload or preview,
        "cart_idempotency_key": idempotency_key,
        "presales_flow_status": "completed" if success else "failed",
        "cart_validation_status": "",
        "trace": {"cart_execute": {"status": run.status, "success": success}},
    }


async def cart_reply(state, config=None) -> dict:
    draft = state.get("cart_draft") or {}
    total = draft.get("total_amount", 0)
    return {
        "answer": (
            f"已为您生成意向单 {state.get('cart_no', '')}，意向金额 ¥{float(total):.2f}。"
            "这只是购物车草稿，尚未支付，需要您自行前往结算页面完成下单。"
        ),
        "presales_flow_status": "completed",
        "trace": {"presales": "cart_reply"},
    }


async def cart_failure_reply(state, config=None) -> dict:
    return {
        "answer": "意向单提交失败，暂时不敢确认结果，建议您稍后再试或转接人工客服。",
        "presales_flow_status": "failed",
        "suggested_actions": [
            {"type": "transfer_human", "reason_code": "cart_execute_failed"}],
        "trace": {"presales": "cart_failure"},
    }


async def cart_unavailable_reply(state, config=None) -> dict:
    unavailable = [
        item.get("product_name") or item.get("product_id")
        for item in (state.get("cart_draft") or {}).get("items", [])
        if not item.get("available", True)
    ]
    names = "、".join(unavailable)
    detail = f"商品 {names} 当前库存不足，" if names else "当前商品库存不足，"
    return {
        "answer": detail + "本次未加购，也未预留库存。您可以重新选择有货商品。",
        "presales_flow_status": "unavailable",
        "trace": {"presales": "cart_unavailable"},
    }


async def cart_cancelled_reply(state, config=None) -> dict:
    return {
        "answer": "好的，已取消加购，需要时再告诉我。",
        "presales_flow_status": "cancelled",
        "trace": {"presales": "cart_cancelled"},
    }
