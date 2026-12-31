"""售后联合诊断只读服务（复用于多 Agent 售后专家，严禁触发 interrupt 与写操作）。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import HumanMessage

from app.core import diagnosis_status as ds
from app.db import diagnosis_repository
from app.graph import diagnosis_flow
from app.tools import business

logger = logging.getLogger(__name__)

DiagnosisReadStatus = Literal[
    "ok",
    "no_order",
    "needs_order_selection",
    "needs_item_selection",
    "failed",
]


@dataclass(frozen=True)
class DiagnosisReadResult:
    status: DiagnosisReadStatus
    order_id: str = ""
    product_id: str = ""
    product_name: str = ""
    facts_summary: str = ""
    entitlement_snapshot: dict = field(default_factory=dict)
    allowed_actions: list[str] = field(default_factory=list)
    proposed_action: str = "none"
    steps: list[dict] = field(default_factory=list)
    evidence_notes: list[str] = field(default_factory=list)
    reply_text: str = ""
    order_options: list[dict] = field(default_factory=list)
    refund_owned: bool = False
    ticket_draft: dict = field(default_factory=dict)
    refund_draft: dict = field(default_factory=dict)
    handles: list[str] = field(default_factory=list)


async def run_readonly_diagnosis(
    user_id: str,
    query: str,
    *,
    conversation_id: int = 0,
    entities: dict | None = None,
) -> DiagnosisReadResult:
    """无 interrupt 只读诊断：锁单 → 读事实 → 权益快照 → 排障/动作决策。"""
    if not user_id:
        return DiagnosisReadResult(status="failed")

    ephemeral_state: dict = {
        "messages": [HumanMessage(content=query)],
        "resolved_query": query,
        "conversation_id": conversation_id,
        "user_id": user_id,
        "entities": dict(entities or {}),
    }

    try:
        orders = await business.list_user_orders(user_id)
    except Exception:
        logger.warning("售后只读诊断查询用户订单失败 user_id=%s", user_id, exc_info=True)
        return DiagnosisReadResult(status="failed")

    if not orders:
        return DiagnosisReadResult(status="no_order")

    ref = diagnosis_flow._order_reference(ephemeral_state, orders)
    order_id: str | None = None
    if isinstance(ref, str) and ref != "__ambiguous_order_reference__":
        if await business.owns_order(user_id, ref):
            order_id = ref

    if order_id is None:
        if ref is not None:
            handles = [str(o["order_id"]) for o in orders[:5] if o.get("order_id")]
            return DiagnosisReadResult(
                status="needs_order_selection",
                order_options=orders[:5],
                handles=handles,
            )
        matched = diagnosis_flow._match_orders_by_keyword(query, orders)
        if len(matched) == 1:
            order_id = matched[0]["order_id"]
        elif len(orders) == 1:
            order_id = orders[0]["order_id"]
        else:
            candidates = matched[:5] if matched else orders[:5]
            handles = [str(o["order_id"]) for o in candidates if o.get("order_id")]
            return DiagnosisReadResult(
                status="needs_order_selection",
                order_options=candidates,
                handles=handles,
            )

    try:
        order_facts = await diagnosis_repository.get_order_diagnosis_facts(order_id)
    except Exception:
        logger.warning("售后只读诊断读取订单事实失败 order_id=%s", order_id, exc_info=True)
        return DiagnosisReadResult(status="failed", order_id=order_id)

    if not order_facts or not order_facts.get("items"):
        return DiagnosisReadResult(status="no_order", order_id=order_id)

    item = diagnosis_flow._select_item(order_facts, query, ephemeral_state["entities"])
    if not item:
        return DiagnosisReadResult(
            status="needs_item_selection",
            order_id=order_id,
            handles=[order_id],
        )

    flat_facts = diagnosis_flow._flatten_facts(order_facts, item)
    refund_owned = await business.owns_order(user_id, order_id)
    case = {
        "case_id": f"diag-ro-{conversation_id}-{order_id}-{item.get('order_item_id')}",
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
        "item_options": diagnosis_flow._item_options(order_facts.get("items") or [item]),
        "order_options": [{
            "order_id": order_id,
            "product": item.get("product_name") or "",
            "status": order_facts.get("order_status") or "",
            "amount": float(order_facts.get("total_amount") or 0) or 0,
        }],
        "symptoms": [query[:200]],
        "user_facts": {},
        "step_attempts": [],
        "suggested_step_ids": [],
        "evidence_notes": [],
        "evidence_gathered": False,
        "refund_owned": refund_owned,
        "stage": ds.GATHERING,
        "snapshot": {},
    }

    ephemeral_state["diagnostic_case"] = case
    ephemeral_state["diagnostic_decision"] = {}
    out = await diagnosis_flow.decide_diagnosis(ephemeral_state)

    final_case = out.get("diagnostic_case") or case
    decision = out.get("diagnostic_decision") or {}
    if decision.get("kind") == "failed":
        return DiagnosisReadResult(status="failed", order_id=order_id, handles=[order_id])

    snapshot = final_case.get("snapshot") or {}
    handles = [order_id]
    pid = str(final_case.get("product_id") or "").strip()
    if pid and pid not in handles:
        handles.append(pid)

    proposed_action = str(decision.get("action") or "none")
    ticket_draft: dict = {}
    refund_draft: dict = {}
    if proposed_action == "create_ticket":
        ticket_draft = {
            "ticket_type": "售后",
            "description": diagnosis_flow._ticket_description(final_case, decision),
        }
    elif proposed_action == "quality_refund_form" and refund_owned:
        refund_draft = {
            "order_item_id": final_case.get("order_item_id"),
            "product_name": final_case.get("product_name") or "",
            "quantity": final_case.get("quantity"),
            "line_amount": final_case.get("line_amount") or "",
            "order_id": order_id,
            "conversation_id": int(conversation_id or 0),
            "description": diagnosis_flow._refund_description(final_case, decision),
            "item_options": final_case.get("item_options") or [],
            "order_options": final_case.get("order_options") or [],
        }

    return DiagnosisReadResult(
        status="ok",
        order_id=order_id,
        product_id=pid,
        product_name=str(final_case.get("product_name") or ""),
        facts_summary=diagnosis_flow._facts_summary(final_case, snapshot),
        entitlement_snapshot=snapshot,
        allowed_actions=list(final_case.get("allowed_actions") or []),
        proposed_action=proposed_action,
        steps=list(decision.get("steps") or []),
        evidence_notes=list(final_case.get("evidence_notes") or []),
        reply_text=str(decision.get("reply_text") or ""),
        refund_owned=refund_owned,
        ticket_draft=ticket_draft,
        refund_draft=refund_draft,
        handles=handles,
    )
