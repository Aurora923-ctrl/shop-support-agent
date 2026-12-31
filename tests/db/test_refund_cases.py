from datetime import timedelta
from decimal import Decimal

import asyncio

import pytest
from sqlalchemy import func, select

from app.core.refund_application import RefundApplicationService
from app.core.refund_clock import business_now
from app.core.refund_policy import QualityRefundPolicy, evaluate_quality_refund
from app.core.refund_provider import MockRefundProvider
from app.db import repository, shop_repository
from app.db.models import (
    Conversation, HandoffTask, LogisticsEvent, MockRefundReceipt, Order, OrderItem,
    Product, RefundCase, RefundDecisionRecord, RefundFactSnapshot, RefundOperation, Ticket,
)
from app.db.refund_repository import RefundError, transition


async def _scenario(factory, *, amount=Decimal("25.00"), second_item=False,
                    is_custom=False, is_fresh=False, no_no_reason_return=False):
    now = business_now()
    conversation_id = await repository.create_conversation("u1")
    async with factory() as session:
        session.add(Product(
            product_id="P-REFUND", name="咖啡机", spec="标准",
            price=amount, policy_attributes_verified=True,
            is_custom=is_custom, is_fresh=is_fresh,
            no_no_reason_return=no_no_reason_return))
        session.add(Order(
            order_id="R-ORDER", user_id="u1", status="已签收",
            total_amount=amount * (2 if second_item else 1),
            tracking_no="R-TRACK", created_at=now - timedelta(days=2)))
        await session.flush()
        first = OrderItem(
            order_id="R-ORDER", product_id="P-REFUND",
            product_name_snapshot="咖啡机", unit_price=amount, quantity=1)
        session.add(first)
        if second_item:
            session.add(OrderItem(
                order_id="R-ORDER", product_id="P-REFUND",
                product_name_snapshot="咖啡机配件", unit_price=amount, quantity=1))
        session.add(LogisticsEvent(
            tracking_no="R-TRACK", seq=1, status_code="DELIVERED",
            city="上海", event_desc="已签收", event_time=now - timedelta(days=1)))
        await session.flush()
        item_id = first.id
        await session.commit()
    return conversation_id, item_id


@pytest.mark.asyncio
async def test_quality_refund_confirmation_is_item_scoped_and_idempotent(db_session_factory):
    cid, item_id = await _scenario(db_session_factory, second_item=True)
    service = RefundApplicationService()
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "咖啡机无法启动")
    assert case["status"] == "awaiting_evidence"
    assert case["order_item_id"] == item_id
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-one", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="a" * 64)
    preview = await service.preview("u1", case["case_id"])
    assert preview["status"] == "awaiting_confirmation"
    assert preview["approved_amount"] == "25.00"
    async with db_session_factory() as session:
        decision = await session.get(RefundDecisionRecord, preview["decision_id"])
        snapshot = await session.get(RefundFactSnapshot, decision.snapshot_id)
        replayed = evaluate_quality_refund(
            snapshot.facts, QualityRefundPolicy(**decision.policy))
        assert all(decision.result[key] == value for key, value in replayed.items())
    args = ("u1", case["case_id"], preview["authorization"],
            preview["payload_hash"], preview["decision_id"], True)
    first = await service.confirm(*args)
    retry = await service.confirm(*args)
    assert first["status"] == "refunded"
    assert retry["operation_id"] == first["operation_id"]
    async with db_session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(RefundOperation)) == 1
        assert await session.scalar(select(func.count()).select_from(MockRefundReceipt)) == 1


@pytest.mark.asyncio
async def test_refund_provider_failure_is_terminal(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)

    class FailureProvider(MockRefundProvider):
        async def submit(self, key, digest, *, mode="success"):
            return await super().submit(key, digest, mode="failure")

    service = RefundApplicationService(provider=FailureProvider())
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备发生故障")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-failure", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="6" * 64)
    preview = await service.preview("u1", case["case_id"])
    failed = await service.confirm(
        "u1", case["case_id"], preview["authorization"], preview["payload_hash"],
        preview["decision_id"], True)

    assert failed["status"] == "refund_failed"
    assert failed["operation_status"] == "failure"
    async with db_session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(RefundOperation)) == 1
        assert await session.scalar(select(func.count()).select_from(MockRefundReceipt)) == 1


@pytest.mark.asyncio
async def test_human_approval_returns_to_confirmation_and_survives_preview(db_session_factory):
    cid, item_id = await _scenario(db_session_factory, amount=Decimal("150.00"))
    service = RefundApplicationService()
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备工作异常")
    assert case["status"] == "awaiting_evidence"
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-review", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="c" * 64)
    case = await service.preview("u1", case["case_id"])
    assert case["status"] == "manual_review"
    assert case["review_type"] == "refund_qualification"
    assert case["user_message"] == "退款申请正在由平台审核，审核结果会更新在本案件中。"
    async with db_session_factory() as session:
        stored = await session.get(RefundCase, case["case_id"])
        ticket = await session.get(Ticket, stored.review_ticket_no)
        conversation = await session.get(Conversation, cid)
        assert ticket is not None
        assert ticket.ticket_type == "退款"
        assert await session.scalar(select(HandoffTask).where(
            HandoffTask.conversation_id == cid
        )) is None
        assert conversation.control_mode == "bot"
    reviewed = await service.review(
        case["case_id"], "admin-1", "admin", True, "核验凭证和订单")
    assert reviewed["status"] == "awaiting_confirmation"
    preview = await service.preview("u1", case["case_id"])
    assert preview["status"] == "awaiting_confirmation"
    assert preview["decision"]["reason_code"] == "human_approved"
    assert preview.get("authorization")


@pytest.mark.asyncio
async def test_timeout_after_acceptance_reconciles_original_command(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)

    class LostResponseProvider(MockRefundProvider):
        async def submit(self, key, digest, *, mode="success"):
            return await super().submit(key, digest, mode="timeout_after")

    service = RefundApplicationService(provider=LostResponseProvider())
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备发生故障")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-timeout", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="b" * 64)
    preview = await service.preview("u1", case["case_id"])
    pending = await service.confirm(
        "u1", case["case_id"], preview["authorization"], preview["payload_hash"],
        preview["decision_id"], True)
    assert pending["status"] == "refund_pending"
    assert pending["operation_status"] == "unknown"
    resolved = await RefundApplicationService().reconcile("u1", case["case_id"])
    assert resolved["status"] == "refunded"
    async with db_session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(MockRefundReceipt)) == 1
        assert await session.scalar(select(func.count()).select_from(Ticket)) == 0


@pytest.mark.asyncio
async def test_timeout_before_acceptance_stays_pending_without_blind_retry(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)

    class TimeoutBeforeProvider(MockRefundProvider):
        async def submit(self, key, digest, *, mode="success"):
            raise TimeoutError("provider timeout before acceptance")

    service = RefundApplicationService(provider=TimeoutBeforeProvider())
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备发生故障")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-timeout-before", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="3" * 64)
    preview = await service.preview("u1", case["case_id"])
    pending = await service.confirm(
        "u1", case["case_id"], preview["authorization"], preview["payload_hash"],
        preview["decision_id"], True)
    assert pending["status"] == "refund_pending"
    assert pending["operation_status"] == "unknown"

    reconciled = await RefundApplicationService().reconcile("u1", case["case_id"])
    assert reconciled["status"] == "refund_pending"
    assert reconciled["operation_status"] == "unknown"
    async with db_session_factory() as session:
        operation = await session.scalar(
            select(RefundOperation).where(RefundOperation.case_id == case["case_id"]))
        assert operation.idempotency_key == f"refund:{case['case_id']}"
        assert await session.scalar(select(func.count()).select_from(MockRefundReceipt)) == 0


@pytest.mark.asyncio
async def test_concurrent_confirm_creates_one_operation_and_one_receipt(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)

    class DelayedProvider(MockRefundProvider):
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def submit(self, key, digest, *, mode="success"):
            self.started.set()
            await self.release.wait()
            return await super().submit(key, digest, mode=mode)

    provider = DelayedProvider()
    service = RefundApplicationService(provider=provider)
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备发生故障")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-concurrent-confirm", storage_path="unused",
        media_type="image/png", byte_size=8, sha256="4" * 64)
    preview = await service.preview("u1", case["case_id"])
    args = (
        "u1", case["case_id"], preview["authorization"], preview["payload_hash"],
        preview["decision_id"], True,
    )
    first_task = asyncio.create_task(service.confirm(*args))
    await provider.started.wait()
    second_task = asyncio.create_task(service.confirm(*args))
    second = await second_task
    assert second["operation_id"]
    provider.release.set()
    first = await first_task

    assert first["operation_id"] == second["operation_id"]
    assert first["status"] == "refunded"
    async with db_session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(RefundOperation)) == 1
        assert await session.scalar(select(func.count()).select_from(MockRefundReceipt)) == 1


@pytest.mark.asyncio
async def test_illegal_refund_state_transition_is_rejected(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)
    service = RefundApplicationService()
    case_view = await service.prepare("u1", cid, "R-ORDER", item_id, "设备发生故障")
    async with db_session_factory() as session:
        async with session.begin():
            case = await session.get(RefundCase, case_view["case_id"])
            with pytest.raises(RefundError, match="illegal_state_transition"):
                transition(session, case, "refunded", "test_invalid_jump")
            assert case.status == "awaiting_evidence"


@pytest.mark.asyncio
async def test_wrong_owner_and_item_are_not_disclosed(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)
    service = RefundApplicationService()
    with pytest.raises(RefundError) as error:
        await service.prepare("someone-else", cid, "R-ORDER", item_id, "商品出现故障")
    assert error.value.status == 404
    with pytest.raises(RefundError) as error:
        await service.prepare("u1", cid, "R-ORDER", item_id + 99, "商品出现故障")
    assert error.value.status == 404


@pytest.mark.asyncio
async def test_product_level_case_is_visible_in_order_refund_status(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)
    service = RefundApplicationService()
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "咖啡机无法启动")

    status = await shop_repository.get_refund_status("R-ORDER")

    assert status["return_code"] == "AUDITING"
    assert status["scope"] == "item"
    assert status["case_id"] == case["case_id"]
    assert status["order_item_id"] == item_id
    assert status["product_name"] == "咖啡机"


@pytest.mark.asyncio
async def test_human_rejection_is_terminal_and_creates_no_refund_operation(db_session_factory):
    cid, item_id = await _scenario(db_session_factory, amount=Decimal("150.00"))
    service = RefundApplicationService()
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备工作异常")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-review-rejected", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="d" * 64)
    case = await service.preview("u1", case["case_id"])
    rejected = await service.review(
        case["case_id"], "admin-1", "admin", False, "凭证无法证明故障")
    assert rejected["status"] == "rejected"
    assert (await service.preview("u1", case["case_id"]))["status"] == "rejected"
    with pytest.raises(RefundError, match="invalid_review_state"):
        await service.review(
            case["case_id"], "admin-1", "admin", True, "尝试重新同意退款")
    async with db_session_factory() as session:
        stored = await session.get(RefundCase, case["case_id"])
        ticket = await session.get(Ticket, stored.review_ticket_no)
        assert stored.active_order_item_id is None
        assert ticket.status == "已处理"
        assert await session.scalar(select(func.count()).select_from(RefundOperation)) == 0
        assert await session.scalar(select(func.count()).select_from(MockRefundReceipt)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["is_custom", "is_fresh"])
async def test_restricted_product_types_require_manual_review(db_session_factory, flag):
    cid, item_id = await _scenario(db_session_factory, **{flag: True})
    service = RefundApplicationService()
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备工作异常")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id=f"evidence-{flag}", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="e" * 64)
    reviewed = await service.preview("u1", case["case_id"])
    assert reviewed["status"] == "manual_review"
    assert reviewed["decision"]["reason_code"] in {
        "custom_product_review", "fresh_product_review",
    }


@pytest.mark.asyncio
async def test_no_reason_return_flag_does_not_block_quality_refund(db_session_factory):
    cid, item_id = await _scenario(db_session_factory, no_no_reason_return=True)
    service = RefundApplicationService()
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备工作异常")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-quality", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="f" * 64)
    reviewed = await service.preview("u1", case["case_id"])
    assert reviewed["status"] == "awaiting_confirmation"


@pytest.mark.asyncio
async def test_concurrent_prepare_creates_one_case(db_session_factory):
    cid = await repository.create_conversation("u1")
    async with db_session_factory() as session:
        now = business_now()
        session.add(Product(
            product_id="P-CONCURRENT", name="商品", spec="标准", price=Decimal("25.00"),
            policy_attributes_verified=True))
        session.add(Order(
            order_id="C-ORDER", user_id="u1", status="已签收", total_amount=Decimal("25.00"),
            tracking_no="C-TRACK", created_at=now - timedelta(days=2)))
        await session.flush()
        item = OrderItem(
            order_id="C-ORDER", product_id="P-CONCURRENT", product_name_snapshot="商品",
            unit_price=Decimal("25.00"), quantity=1)
        session.add(item)
        session.add(LogisticsEvent(
            tracking_no="C-TRACK", seq=1, status_code="DELIVERED", city="上海",
            event_desc="已签收", event_time=now - timedelta(days=1)))
        await session.flush()
        item_id = item.id
        await session.commit()
    results = await asyncio.gather(*[
        RefundApplicationService().prepare(
            "u1", cid, "C-ORDER", item_id, "商品无法正常工作")
        for _ in range(2)
    ])
    assert {row["case_id"] for row in results}.__len__() == 1
    async with db_session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(RefundCase)) == 1


@pytest.mark.asyncio
async def test_internal_provider_error_is_not_reported_as_unknown(db_session_factory):
    cid, item_id = await _scenario(db_session_factory)

    class BrokenProvider(MockRefundProvider):
        async def submit(self, key, digest, *, mode="success"):
            raise ValueError("provider client bug")

    service = RefundApplicationService(provider=BrokenProvider())
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备工作异常")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-provider-bug", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="1" * 64)
    preview = await service.preview("u1", case["case_id"])
    with pytest.raises(ValueError, match="provider client bug"):
        await service.confirm(
            "u1", case["case_id"], preview["authorization"], preview["payload_hash"],
            preview["decision_id"], True)


@pytest.mark.asyncio
async def test_review_requires_admin_role(db_session_factory):
    cid, item_id = await _scenario(db_session_factory, amount=Decimal("150.00"))
    service = RefundApplicationService()
    case = await service.prepare("u1", cid, "R-ORDER", item_id, "设备工作异常")
    await service.save_evidence(
        "u1", case["case_id"], case["authorization"], cid,
        id="evidence-role", storage_path="unused", media_type="image/png",
        byte_size=8, sha256="2" * 64)
    await service.preview("u1", case["case_id"])
    with pytest.raises(RefundError) as error:
        await service.review(case["case_id"], "customer-1", "customer", False, "无权限审核")
    assert error.value.status == 403


@pytest.mark.asyncio
async def test_unshipped_refund_skips_evidence_and_confirms_directly(db_session_factory):
    now = business_now()
    cid = await repository.create_conversation("u1")
    async with db_session_factory() as session:
        session.add(Product(
            product_id="P-UNSHIP", name="猫粮", spec="标准装",
            price=Decimal("68.00"), policy_attributes_verified=True))
        session.add(Order(
            order_id="R-UNSHIP", user_id="u1", status="已付款",
            total_amount=Decimal("68.00"), tracking_no=None,
            created_at=now - timedelta(hours=2)))
        await session.flush()
        item = OrderItem(
            order_id="R-UNSHIP", product_id="P-UNSHIP",
            product_name_snapshot="猫粮", unit_price=Decimal("68.00"), quantity=1)
        session.add(item)
        await session.flush()
        item_id = item.id
        await session.commit()

    service = RefundApplicationService()
    case = await service.prepare(
        "u1", cid, "R-UNSHIP", item_id, "订单尚未发货，申请仅退款",
        reason_code="unshipped_refund",
    )
    assert case["status"] == "awaiting_confirmation"
    assert case["decision"]["reason_code"] == "unshipped_auto_refund"
    assert case["approved_amount"] == "68.00"
    done = await service.confirm(
        "u1", case["case_id"], case["authorization"],
        case["payload_hash"], case["decision_id"], True,
    )
    assert done["status"] == "refunded"


