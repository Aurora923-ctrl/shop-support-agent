"""Product-level refund use cases, independent of the conversation checkpoint.

退款三段式的第 2 段：服务端规则与授权。prepare/save_evidence/preview 基于真实订单事实
重算资格与金额并签发一次性授权令牌，第 3 段（app/api/refund_cases.py 的 confirm）凭令牌
完成写入。本服务不依赖任何会话状态，也不能被模型直接调用。
"""
from datetime import datetime, timedelta
from decimal import Decimal
import secrets

from sqlalchemy import func, select

import app.db.base as db
from app.core.refund_clock import business_now
from app.core.refund_policy import POLICY, evaluate_quality_refund
from app.core.refund_provider import MockRefundProvider
from app.db.models import (
    LogisticsEvent, OrderItem, Product, RefundAuthorization, RefundCase,
    RefundDecisionRecord, RefundEvidence, RefundFactSnapshot, RefundOperation,
    RefundStateTransition, Ticket,
)
from app.db.refund_repository import (
    RefundError, authorize_item, new_id, owned_case, payload_hash, transition,
)


def _view(case):
    return {
        "case_id": case.case_id, "conversation_id": case.conversation_id,
        "order_id": case.order_id, "order_item_id": case.order_item_id,
        "quantity": case.quantity, "reason_code": case.reason_code,
        "description": case.description, "claimed_amount": str(case.claimed_amount),
        "approved_amount": str(case.approved_amount) if case.approved_amount is not None else None,
        "status": case.status, "decision_id": case.current_decision_id,
        "review_ticket_no": case.review_ticket_no, "simulated": True,
        # 退款资格审核属于后台审核，不代表客服坐席已经接管会话。
        "review_type": "refund_qualification",
        "user_message": (
            "退款申请正在由平台审核，审核结果会更新在本案件中。"
            if case.status == "manual_review" else None
        ),
    }


async def _facts(session, case):
    order, item = await authorize_item(
        session, case.user_id, case.conversation_id, case.order_id, case.order_item_id)
    product = await session.get(Product, item.product_id)
    total = await session.scalar(select(func.sum(
        OrderItem.unit_price * OrderItem.quantity)).where(OrderItem.order_id == order.order_id))
    delivered = None
    if order.tracking_no:
        delivered = await session.scalar(select(func.min(LogisticsEvent.event_time)).where(
            LogisticsEvent.tracking_no == order.tracking_no,
            LogisticsEvent.status_code == "DELIVERED"))
    evidence = list((await session.scalars(select(RefundEvidence).where(
        RefundEvidence.case_id == case.case_id,
        RefundEvidence.user_id == case.user_id).order_by(RefundEvidence.id))).all())
    return {
        "user_id": case.user_id, "order_id": case.order_id,
        "order_item_id": item.id, "product_id": item.product_id,
        "product_name": item.product_name_snapshot,
        "order_status": order.status, "quantity": item.quantity,
        "reason_code": case.reason_code,
        "delivered_at": delivered.isoformat() if delivered else None,
        "item_payable_amount": str(item.unit_price * item.quantity),
        "amount_verified": total == order.total_amount and item.quantity > 0,
        "claimed_amount": str(case.claimed_amount), "description": case.description,
        "product_metadata_verified": bool(product and product.policy_attributes_verified),
        "product_flags": {
            "is_custom": product.is_custom if product else None,
            "is_fresh": product.is_fresh if product else None,
            "no_no_reason_return": product.no_no_reason_return if product else None,
        },
        "evidence": [{"id": row.id, "sha256": row.sha256} for row in evidence],
        "evaluated_at": business_now().isoformat(),
    }


def _confirmation_payload(case, facts):
    return {
        "case_id": case.case_id, "order_id": case.order_id,
        "order_item_id": case.order_item_id, "quantity": case.quantity,
        "approved_amount": str(case.approved_amount), "description": case.description,
        "reason_code": case.reason_code, "decision_id": case.current_decision_id,
        "evidence": facts["evidence"],
    }


def _evidence_view(row):
    return {
        "evidence_id": row.id,
        "media_type": row.media_type,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


async def _decision(session, case, facts, result, *, reviewer=None):
    snapshot = RefundFactSnapshot(
        snapshot_id=new_id("FS"), case_id=case.case_id,
        facts=facts, captured_at=business_now())
    session.add(snapshot)
    await session.flush()
    decision = RefundDecisionRecord(
        decision_id=new_id("DEC"), case_id=case.case_id, snapshot_id=snapshot.snapshot_id,
        decision=result["decision"], reason_code=result["reason_code"],
        policy_version=POLICY.version, policy=POLICY.to_dict(),
        result={**result, "reviewer_id": reviewer})
    session.add(decision)
    await session.flush()
    case.current_decision_id = decision.decision_id
    case.approved_amount = (
        Decimal(result["approved_amount"]) if result["approved_amount"] is not None else None)
    return decision


def _grant(session, case, purpose, digest=None):
    token = secrets.token_urlsafe(32)
    grant = RefundAuthorization(
        token_hash=payload_hash({"token": token}), user_id=case.user_id,
        conversation_id=case.conversation_id, order_id=case.order_id,
        case_id=case.case_id, purpose=purpose, decision_id=case.current_decision_id,
        payload_hash=digest, expires_at=business_now() + timedelta(minutes=15))
    session.add(grant)
    return token


async def _check_grant(session, case, token, purpose, *, consumed_ok=False):
    grant = await session.scalar(select(RefundAuthorization).where(
        RefundAuthorization.token_hash == payload_hash({"token": token})).with_for_update())
    if (grant is None or grant.case_id != case.case_id or grant.purpose != purpose
            or grant.user_id != case.user_id or grant.conversation_id != case.conversation_id
            or grant.order_id != case.order_id):
        raise RefundError("invalid_authorization", 403)
    if not (consumed_ok and grant.consumed_at is not None):
        if grant.consumed_at is not None or grant.expires_at <= business_now():
            raise RefundError("expired_authorization", 403)
    return grant


class RefundApplicationService:
    def __init__(self, provider=None):
        self.provider = provider or MockRefundProvider()

    async def prepare(self, user_id, conversation_id, order_id, order_item_id, description,
                      *, reason_code: str = "quality_issue"):
        description = description.strip()
        if not 4 <= len(description) <= 1000:
            raise RefundError("description_required", 422)
        if reason_code not in {"quality_issue", "unshipped_refund"}:
            raise RefundError("invalid_reason_code", 422)
        async with db.async_session() as session:
            async with session.begin():
                order, item = await authorize_item(
                    session, user_id, conversation_id, order_id, order_item_id)
                case = await session.scalar(select(RefundCase).where(
                    RefundCase.active_order_item_id == item.id).with_for_update())
                if case is not None:
                    if (case.conversation_id != conversation_id
                            or case.description != description
                            or case.reason_code != reason_code):
                        raise RefundError("active_refund_exists")
                else:
                    key_payload = {
                        "user": user_id, "conversation": conversation_id,
                        "item": item.id, "description": description,
                    }
                    if reason_code != "quality_issue":
                        key_payload["reason_code"] = reason_code
                    key = payload_hash(key_payload)
                    case = await session.scalar(select(RefundCase).where(
                        RefundCase.case_idempotency_key == key))
                    if case is not None:
                        return _view(case)
                    case = RefundCase(
                        case_id=new_id("RC"), user_id=user_id, conversation_id=conversation_id,
                        order_id=order.order_id, order_item_id=item.id,
                        active_order_item_id=item.id, case_idempotency_key=key,
                        reason_code=reason_code,
                        description=description, claimed_amount=item.unit_price * item.quantity,
                        quantity=item.quantity, status="draft")
                    session.add(case)
                    await session.flush()
                    session.add(RefundStateTransition(
                        transition_id=new_id("TR"), case_id=case.case_id,
                        from_status=None, to_status="draft", reason_code="user_request",
                        operator_type="user", operator_id=user_id))
                return await self._evaluate(session, case)

    async def _evaluate(self, session, case):
        if case.status not in {
            "draft", "awaiting_information", "awaiting_evidence", "awaiting_confirmation",
        }:
            return _view(case)
        facts = await _facts(session, case)
        if case.status == "awaiting_confirmation":
            previous = await session.get(RefundDecisionRecord, case.current_decision_id)
            if previous.result.get("reviewer_id"):
                snapshot = await session.get(RefundFactSnapshot, previous.snapshot_id)
                if ({k: v for k, v in facts.items() if k != "evaluated_at"} ==
                        {k: v for k, v in snapshot.facts.items() if k != "evaluated_at"}
                        and previous.policy == POLICY.to_dict()):
                    digest = payload_hash(_confirmation_payload(case, facts))
                    return {**_view(case), "decision": previous.result,
                            "product_name": facts["product_name"], "payload_hash": digest,
                            "authorization": _grant(session, case, "confirm", digest)}
        transition(session, case, "facts_verified", "evaluate")
        result = evaluate_quality_refund(facts)
        await _decision(session, case, facts, result)
        target = {
            "eligible": "awaiting_confirmation", "manual_review": "manual_review",
            "ineligible": "rejected", "evidence_required": "awaiting_evidence",
            "needs_information": "awaiting_information",
        }[result["decision"]]
        transition(session, case, target, result["reason_code"])
        if target == "manual_review":
            await self._review_ticket(session, case)
        view = {**_view(case), "decision": result, "product_name": facts["product_name"]}
        if target == "awaiting_evidence":
            view["authorization"] = _grant(session, case, "evidence")
        elif target == "awaiting_confirmation":
            digest = payload_hash(_confirmation_payload(case, facts))
            view["payload_hash"] = digest
            view["authorization"] = _grant(session, case, "confirm", digest)
        return view

    @staticmethod
    async def _review_ticket(session, case):
        if case.review_ticket_no is None:
            no = "R" + secrets.token_hex(15)
            session.add(Ticket(
                ticket_no=no, conversation_id=case.conversation_id,
                description=f"退款审核 {case.case_id}: {case.description}",
                ticket_type="退款", idempotency_key=f"review:{case.case_id}"))
            await session.flush()
            case.review_ticket_no = no
        else:
            ticket = await session.get(Ticket, case.review_ticket_no)
            ticket.status = "待处理"

    async def preview(self, user_id, case_id):
        async with db.async_session() as session:
            async with session.begin():
                case = await owned_case(session, user_id, case_id)
                view = await self._evaluate(session, case)
                rows = await session.scalars(select(RefundEvidence).where(
                    RefundEvidence.case_id == case_id,
                    RefundEvidence.user_id == user_id,
                ).order_by(RefundEvidence.created_at, RefundEvidence.id))
                view["evidence"] = [_evidence_view(row) for row in rows]
                return view

    async def detail(self, user_id, case_id):
        async with db.async_session() as session:
            async with session.begin():
                case = await owned_case(session, user_id, case_id)
                operation = await session.scalar(select(RefundOperation).where(
                    RefundOperation.case_id == case_id))
                view = _view(case)
                rows = await session.scalars(select(RefundEvidence).where(
                    RefundEvidence.case_id == case_id,
                    RefundEvidence.user_id == user_id,
                ).order_by(RefundEvidence.created_at, RefundEvidence.id))
                view["evidence"] = [_evidence_view(row) for row in rows]
                if case.status == "awaiting_evidence":
                    view["authorization"] = _grant(session, case, "evidence")
                if operation:
                    view["operation_id"] = operation.operation_id
                    view["operation_status"] = operation.status
                return view

    async def list_cases(self, user_id):
        async with db.async_session() as session:
            rows = await session.scalars(select(RefundCase).where(
                RefundCase.user_id == user_id).order_by(RefundCase.created_at.desc()).limit(100))
            return [_view(case) for case in rows]

    async def evidence_access(self, user_id, case_id, token, conversation_id):
        async with db.async_session() as session:
            async with session.begin():
                case = await owned_case(session, user_id, case_id)
                if case.conversation_id != conversation_id or case.status != "awaiting_evidence":
                    raise RefundError("invalid_evidence_state")
                await _check_grant(session, case, token, "evidence")
                return _view(case)

    async def save_evidence(self, user_id, case_id, token, conversation_id, **values):
        async with db.async_session() as session:
            async with session.begin():
                case = await owned_case(session, user_id, case_id)
                if case.conversation_id != conversation_id or case.status != "awaiting_evidence":
                    raise RefundError("invalid_evidence_state")
                await _check_grant(session, case, token, "evidence")
                count = await session.scalar(select(func.count()).select_from(RefundEvidence).where(
                    RefundEvidence.case_id == case_id))
                if count >= 5:
                    raise RefundError("evidence_limit")
                session.add(RefundEvidence(
                    user_id=user_id, conversation_id=case.conversation_id,
                    order_id=case.order_id, case_id=case_id, **values))

    async def confirm(self, user_id, case_id, authorization, digest, decision_id, confirmed):
        async with db.async_session() as session:
            async with session.begin():
                case = await owned_case(session, user_id, case_id)
                grant = await _check_grant(
                    session, case, authorization, "confirm", consumed_ok=True)
                if grant.payload_hash != digest or grant.decision_id != decision_id:
                    raise RefundError("confirmation_payload_conflict")
                existing = await session.scalar(select(RefundOperation).where(
                    RefundOperation.case_id == case_id))
                if existing:
                    if confirmed is not True or existing.request_payload_hash != digest:
                        raise RefundError("confirmation_payload_conflict")
                    return {**_view(case), "operation_id": existing.operation_id}
                if case.status != "awaiting_confirmation" or case.current_decision_id != decision_id:
                    raise RefundError("stale_confirmation")
                if type(confirmed) is not bool:
                    raise RefundError("invalid_confirmation", 422)
                if not confirmed:
                    grant.consumed_at = business_now()
                    transition(session, case, "cancelled", "user_cancelled", "user", user_id)
                    return _view(case)
                decision = await session.get(RefundDecisionRecord, decision_id)
                snapshot = await session.get(RefundFactSnapshot, decision.snapshot_id)
                current = await _facts(session, case)
                old = {k: v for k, v in snapshot.facts.items() if k != "evaluated_at"}
                fresh = {k: v for k, v in current.items() if k != "evaluated_at"}
                result = evaluate_quality_refund(current)
                if (old != fresh or decision.policy != POLICY.to_dict()
                        or (not decision.result.get("reviewer_id") and result["decision"] != "eligible")
                        or payload_hash(_confirmation_payload(case, current)) != digest):
                    raise RefundError("facts_changed_reconfirm")
                key = f"refund:{case.case_id}"
                operation = RefundOperation(
                    operation_id=new_id("OP"), case_id=case_id,
                    idempotency_key=key, request_payload_hash=digest,
                    request_payload=_confirmation_payload(case, current),
                    # Durable intent precedes the external call; crash means query, not resubmit.
                    status="unknown", created_at=business_now())
                session.add(operation)
                grant.consumed_at = business_now()
                transition(session, case, "refund_submitting", "user_confirmed", "user", user_id)
        try:
            result = await self.provider.submit(key, digest)
        except (TimeoutError, ConnectionError):
            result = "unknown"
        return await self._finish(user_id, case_id, result)

    async def _finish(self, user_id, case_id, result):
        async with db.async_session() as session:
            async with session.begin():
                case = await owned_case(session, user_id, case_id)
                operation = await session.scalar(select(RefundOperation).where(
                    RefundOperation.case_id == case_id).with_for_update())
                if operation is None:
                    raise RefundError("operation_not_found", 404)
                if operation.status not in {"success", "failure"}:
                    operation.status = result if result in {"success", "failure"} else "unknown"
                    target = {"success": "refunded", "failure": "refund_failed"}.get(
                        operation.status, "refund_pending")
                    if case.status != target:
                        transition(session, case, target, f"mock_{operation.status}")
                return {**_view(case), "operation_id": operation.operation_id,
                        "operation_status": operation.status}

    async def reconcile(self, user_id, case_id):
        async with db.async_session() as session:
            async with session.begin():
                await owned_case(session, user_id, case_id)
                operation = await session.scalar(select(RefundOperation).where(
                    RefundOperation.case_id == case_id))
                if operation is None:
                    raise RefundError("operation_not_found", 404)
                key, digest = operation.idempotency_key, operation.request_payload_hash
        try:
            result = await self.provider.query(key, digest)
        except (TimeoutError, ConnectionError):
            result = "unknown"
        return await self._finish(user_id, case_id, result)

    async def review(self, case_id, reviewer_id, reviewer_role, approve, reason):
        if reviewer_role != "admin":
            raise RefundError("reviewer_forbidden", 403)
        async with db.async_session() as session:
            async with session.begin():
                owner = await session.scalar(select(RefundCase.user_id).where(
                    RefundCase.case_id == case_id))
                if owner is None:
                    raise RefundError("resource_not_found", 404)
                case = await owned_case(session, owner, case_id)
                if case.status != "manual_review":
                    raise RefundError("invalid_review_state")
                if not approve:
                    transition(session, case, "rejected", reason, "reviewer", reviewer_id)
                else:
                    facts = await _facts(session, case)
                    delivery_ok = (
                        facts["order_status"] == "已付款" and not facts["delivered_at"]
                        if case.reason_code == "unshipped_refund"
                        else (
                            facts["order_status"] == "已签收"
                            and bool(facts["delivered_at"])
                            and datetime.fromisoformat(facts["delivered_at"]) <= business_now()
                        )
                    )
                    if (not facts["amount_verified"]
                            or not delivery_ok
                            or facts["quantity"] != case.quantity
                            or Decimal(facts["item_payable_amount"]) != case.claimed_amount
                            or case.claimed_amount <= 0):
                        raise RefundError("review_facts_unverified")
                    result = {
                        "decision": "eligible", "reason_code": "human_approved",
                        "policy_version": POLICY.version, "matched_rules": ["human_approved"],
                        "required_evidence": [], "approved_amount": str(case.claimed_amount),
                        "review_reason": reason,
                    }
                    await _decision(session, case, facts, result, reviewer=reviewer_id)
                    transition(session, case, "awaiting_confirmation", reason, "reviewer", reviewer_id)
                ticket = await session.get(Ticket, case.review_ticket_no)
                if ticket:
                    ticket.status = "已处理"
                return _view(case)

