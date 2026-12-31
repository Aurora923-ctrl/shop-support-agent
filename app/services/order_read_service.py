"""订单与物流只读查询服务（由 direct_query 与多 Agent 订单专家共用）。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Literal

from app.tools import engine, registry

OrderReadStatus = Literal[
    "ok",
    "order_not_owned",
    "order_tool_failure",
    "missing_tracking_no",
    "logistics_tool_failure",
    "logistics_not_found",
]

CallToolFn = Callable[[str, dict, int, dict, str, str], Awaitable[tuple[object, dict | None]]]


@dataclass(frozen=True)
class OrderReadResult:
    status: OrderReadStatus
    order: dict | None = None
    logistics: dict | None = None
    audit_id: int | None = None
    handles: list[str] = field(default_factory=list)


async def default_call_tool(
    name: str,
    args: dict,
    conversation_id: int,
    specs: dict,
    user_id: str,
    call_id: str,
) -> tuple[object, dict | None]:
    """经统一执行引擎调用工具，并尝试把 JSON 结果解析成 dict。"""
    run = await engine.execute_tool_call(
        {"name": name, "args": args, "id": call_id},
        conversation_id,
        specs,
        user_id=user_id,
    )
    payload = None
    try:
        parsed = json.loads(run.tool_message.content)
        if isinstance(parsed, dict):
            payload = parsed
    except (json.JSONDecodeError, ValueError):
        payload = None
    return run, payload


async def fetch_order_and_logistics(
    user_id: str,
    order_id: str,
    conversation_id: int = 0,
    *,
    include_logistics: bool = False,
    specs: dict | None = None,
    call_tool: CallToolFn | None = None,
    call_id_prefix: str = "dq",
) -> OrderReadResult:
    """确定性查询本人订单（可选续查物流轨迹），不调用 LLM，不触发写操作。"""
    tool_caller = call_tool or default_call_tool
    resolved_specs = (
        specs if specs is not None
        else {s.name: s for s in await registry.get_all_specs()}
    )

    order_run, order_payload = await tool_caller(
        "query_order",
        {"order_id": order_id},
        conversation_id,
        resolved_specs,
        user_id,
        f"{call_id_prefix}-order",
    )
    if not order_run.ok:
        return OrderReadResult(status="order_tool_failure", audit_id=order_run.audit_id)
    if order_payload is None or order_payload.get("code") == "order_not_owned":
        return OrderReadResult(status="order_not_owned", audit_id=order_run.audit_id)

    handles: list[str] = []
    real_order_id = str(order_payload.get("order_id") or "").strip()
    if real_order_id:
        handles.append(real_order_id)

    if not include_logistics:
        return OrderReadResult(
            status="ok",
            order=order_payload,
            audit_id=order_run.audit_id,
            handles=handles,
        )

    tracking_no = str(order_payload.get("tracking_no") or "").strip()
    if not tracking_no:
        return OrderReadResult(
            status="missing_tracking_no",
            order=order_payload,
            audit_id=order_run.audit_id,
            handles=handles,
        )

    log_run, log_payload = await tool_caller(
        "query_logistics",
        {"tracking_no": tracking_no},
        conversation_id,
        resolved_specs,
        user_id,
        f"{call_id_prefix}-logistics",
    )
    if not log_run.ok:
        return OrderReadResult(
            status="logistics_tool_failure",
            order=order_payload,
            audit_id=log_run.audit_id,
            handles=handles,
        )
    if log_payload is None or log_payload.get("code") == "logistics_not_found":
        return OrderReadResult(
            status="logistics_not_found",
            order=order_payload,
            audit_id=log_run.audit_id,
            handles=handles,
        )

    real_tracking_no = str(log_payload.get("tracking_no") or tracking_no).strip()
    if real_tracking_no and real_tracking_no not in handles:
        handles.append(real_tracking_no)

    return OrderReadResult(
        status="ok",
        order=order_payload,
        logistics=log_payload,
        audit_id=log_run.audit_id,
        handles=handles,
    )
