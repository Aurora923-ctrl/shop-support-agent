"""确定性查询直查层（Direct Query Layer）。

把订单/物流类只读状态查询从 main_agent 的 ReAct 环剥离：意图识别命中后，由本模块
确定性地调用业务工具并用模板渲染答复，全程不再调用 LLM 做决策或生成。

设计原则（与项目 Workflow + Agent 混合范式一致）：
- 确定的事交给系统：直查 + 模板，可复现、可审计、零 ReAct；
- 需要推理的事交给 Agent：不满足命中条件一律回退原 ReAct 路径；
- 复用 tools.engine 统一执行通道，继承参数校验、身份注入、超时重试与审计，不造第二套链路。

规格见 docs/设计与计划/specs/2026-11-17-确定性查询直查层.md。
"""
import json
import logging

from app.config import settings
from app.services import order_read_service
from app.tools import business, engine, registry

logger = logging.getLogger(__name__)

# 允许直查的领域：订单状态、物流状态。
DIRECT_ROUTES = frozenset({"order_status_lookup", "logistics_status_lookup"})


def evaluate_direct_query(state) -> tuple[bool, str]:
    """直查命中判定，纯函数；返回 (是否命中, 原因)。边界刻意保守，任一不满足即回退。"""
    if state.get("execution_route") not in DIRECT_ROUTES:
        return False, "route_not_supported"
    if not (state.get("entities") or {}).get("order_id"):
        return False, "missing_order_id"
    return True, "eligible"


def is_direct_query_enabled(state) -> bool:
    """总开关开启且命中判定通过，才允许路由到直查节点。"""
    if not settings.direct_query_enabled:
        return False
    eligible, _ = evaluate_direct_query(state)
    return eligible


# ---------------- 模板渲染（纯函数，不调 LLM） ----------------

def _format_amount(amount) -> str:
    if amount is None:
        return "暂无"
    try:
        return f"¥{float(amount):.2f}"
    except (TypeError, ValueError):
        return "暂无"


def render_order_answer(snapshot: dict) -> str:
    """订单快照 → 固定中文答复。字段缺失显示"暂无"，不臆造。"""
    lines = [
        f"您的订单 {snapshot.get('order_id')} 当前状态：{snapshot.get('status') or '暂无'}",
        f"商品：{snapshot.get('product') or '暂无'}",
        f"下单时间：{snapshot.get('created_at') or '暂无'}",
        f"订单金额：{_format_amount(snapshot.get('amount'))}",
    ]
    tracking_no = snapshot.get("tracking_no")
    if tracking_no:
        lines.append(f"物流单号：{tracking_no}")
    return "\n".join(lines)


def render_logistics_answer(logistics: dict) -> str:
    """物流轨迹（经 mcp_client._fmt_logistics 格式化）→ 固定中文答复。"""
    lines = [
        f"物流单号 {logistics.get('tracking_no')} 当前状态：{logistics.get('status') or '暂无'}",
        f"当前城市：{logistics.get('current_city') or '暂无'}",
    ]
    trace = logistics.get("trace") or []
    if trace:
        lines.append(f"最新轨迹：{trace[-1]}")
    return "\n".join(lines)


# ---------------- 节点内部辅助 ----------------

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


def _success(answer: str, tool_results: dict, base_trace: dict) -> dict:
    return {
        "answer": answer,
        "direct_query_eligible": True,
        "direct_query_reason": "eligible",
        "direct_query_tool_results": tool_results,
        "trace": {**base_trace, "result": "answered"},
    }


def _handoff(reason_code: str, audit_id: int | None, base_trace: dict) -> dict:
    action = {"type": "transfer_human", "reason_code": reason_code}
    if audit_id is not None:
        action["audit_id"] = audit_id
    return {
        "answer": "暂时没有查到确切信息，不敢乱答，建议转接人工客服为您处理。",
        "direct_query_eligible": True,
        "direct_query_reason": reason_code,
        "suggested_actions": [action],
        "trace": {**base_trace, "result": "handoff"},
    }


async def _select_order(user_id: str, base_trace: dict) -> dict:
    return {
        "answer": "没有找到您的这笔订单，请从本人订单中重新选择。",
        "direct_query_eligible": True,
        "direct_query_reason": "order_not_owned",
        "suggested_actions": [
            {"type": "select_order", "orders": await business.list_user_orders(user_id)}],
        "trace": {**base_trace, "result": "select_order"},
    }


# ---------------- 图节点 ----------------

async def direct_query(state, config=None) -> dict:
    """直查节点：确定性调工具 + 模板渲染，不调用 LLM。"""
    conversation_id = state.get("conversation_id", 0)
    user_id = state.get("user_id", "")
    eligible, reason = evaluate_direct_query(state)
    base_trace = {"route": "direct_query", "eligible": eligible, "reason": reason}

    # 防御性兜底：正常 routing 不会把不满足条件的请求送到这里，fail-closed 转人工。
    if not eligible:
        return _handoff("direct_query_ineligible", None, base_trace)

    order_id = state["entities"]["order_id"]
    specs = {s.name: s for s in await registry.get_all_specs()}
    include_logistics = state.get("execution_route") == "logistics_status_lookup"

    res = await order_read_service.fetch_order_and_logistics(
        user_id,
        order_id,
        conversation_id,
        include_logistics=include_logistics,
        specs=specs,
        call_tool=_call_tool,
        call_id_prefix="dq",
    )
    if res.status == "order_not_owned":
        return await _select_order(user_id, base_trace)
    if res.status != "ok":
        return _handoff(res.status, res.audit_id, base_trace)

    if not include_logistics:
        return _success(render_order_answer(res.order or {}),
                        {"order": res.order}, base_trace)
    return _success(render_logistics_answer(res.logistics or {}),
                    {"order": res.order, "logistics": res.logistics}, base_trace)
