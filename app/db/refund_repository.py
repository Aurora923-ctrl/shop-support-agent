"""Session-scoped primitives. The application service owns transaction boundaries."""
import hashlib
import json
import uuid

from sqlalchemy import select

from app.db.models import Conversation, Order, OrderItem, RefundCase, RefundStateTransition


class RefundError(ValueError):
    def __init__(self, code: str, status: int = 409):
        self.code = code
        self.status = status
        super().__init__(code)


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def payload_hash(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


async def authorize_item(session, user_id, conversation_id, order_id, item_id):
    conv = await session.get(Conversation, conversation_id)
    order = await session.scalar(select(Order).where(Order.order_id == order_id).with_for_update())
    item = await session.scalar(select(OrderItem).where(OrderItem.id == item_id).with_for_update())
    if (conv is None or conv.user_id != user_id or order is None
            or order.user_id != user_id or item is None or item.order_id != order_id):
        raise RefundError("resource_not_found", 404)
    return order, item


async def owned_case(session, user_id, case_id):
    row = (await session.execute(select(
        RefundCase.user_id, RefundCase.conversation_id, RefundCase.order_id,
        RefundCase.order_item_id).where(RefundCase.case_id == case_id))).first()
    if row is None or row.user_id != user_id:
        raise RefundError("resource_not_found", 404)
    await authorize_item(
        session, user_id, row.conversation_id, row.order_id, row.order_item_id)
    case = await session.scalar(select(RefundCase).where(
        RefundCase.case_id == case_id).with_for_update().execution_options(populate_existing=True))
    if case is None or case.user_id != user_id:
        raise RefundError("resource_not_found", 404)
    return case


TRANSITIONS = {
    "draft": {"facts_verified", "cancelled"},
    "facts_verified": {"awaiting_information", "awaiting_evidence", "manual_review",
                       "awaiting_confirmation", "rejected"},
    "awaiting_information": {"facts_verified", "cancelled"},
    "awaiting_evidence": {"facts_verified", "cancelled"},
    "awaiting_confirmation": {"facts_verified", "refund_submitting", "cancelled"},
    "manual_review": {"awaiting_confirmation", "rejected", "cancelled"},
    "refund_submitting": {"refund_pending", "refunded", "refund_failed"},
    "refund_pending": {"refunded", "refund_failed"},
    "refund_failed": set(), "refunded": set(),
    "rejected": set(), "cancelled": set(),
}


def transition(session, case, status, reason, operator="system", operator_id=None):
    previous = case.status
    if status not in TRANSITIONS.get(previous, set()):
        raise RefundError("illegal_state_transition")
    case.status = status
    if status in {"rejected", "cancelled", "refund_failed"}:
        case.active_order_item_id = None
    session.add(RefundStateTransition(
        transition_id=new_id("TR"), case_id=case.case_id,
        from_status=previous, to_status=status, reason_code=reason,
        operator_type=operator, operator_id=operator_id,
        decision_id=case.current_decision_id,
    ))
