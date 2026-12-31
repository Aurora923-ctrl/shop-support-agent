"""退款三段式跨边界闭环：会话图只读准备 → HTTP prepare/preview/confirm → 回到图内查询进度。

会话状态在 LangGraph checkpoint，案件状态在 refund_cases 等表；本测试固定两条链路在
quality_refund_form 草稿字段与退款进度答案上的契约，防止任一侧字段改名后静默断链。
"""
from datetime import timedelta
from decimal import Decimal

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import refund_cases as refund_api
from app.auth.dependencies import Principal, get_current_principal
from app.core.refund_clock import business_now
from app.db import repository
from app.db.models import LogisticsEvent, Order, OrderItem, Product
from app.graph import refund_flow


async def _seed(factory):
    now = business_now()
    conversation_id = await repository.create_conversation("u1")
    async with factory() as session:
        session.add(Product(
            product_id="P-LOOP", name="咖啡机", spec="标准",
            price=Decimal("25.00"), policy_attributes_verified=True))
        session.add(Order(
            order_id="LOOP-ORDER", user_id="u1", status="已签收",
            total_amount=Decimal("25.00"), tracking_no="LOOP-TRACK",
            created_at=now - timedelta(days=2)))
        await session.flush()
        item = OrderItem(
            order_id="LOOP-ORDER", product_id="P-LOOP",
            product_name_snapshot="咖啡机", unit_price=Decimal("25.00"), quantity=1)
        session.add(item)
        session.add(LogisticsEvent(
            tracking_no="LOOP-TRACK", seq=1, status_code="DELIVERED",
            city="上海", event_desc="已签收", event_time=now - timedelta(days=1)))
        await session.flush()
        item_id = item.id
        await session.commit()
    return conversation_id, item_id


@pytest.mark.asyncio
async def test_refund_closed_loop_across_graph_and_http_boundary(db_session_factory):
    cid, item_id = await _seed(db_session_factory)

    # ── 第 1 段：会话图只读准备，产出 quality_refund_form 草稿（不写库） ──
    prepared_reply = await refund_flow.refund_reply({
        "conversation_id": cid,
        "order_id": "LOOP-ORDER",
        "refund_item": {"order_item_id": item_id, "product_name": "咖啡机"},
        "refund_items": [{"order_item_id": item_id, "product_name": "咖啡机"}],
        "refund_description": "咖啡机通电以后无法启动",
    })
    action = prepared_reply["suggested_actions"][0]
    assert action["type"] == "quality_refund_form"
    draft = action["draft"]

    app = FastAPI()
    app.include_router(refund_api.router)
    app.dependency_overrides[get_current_principal] = lambda: Principal(
        user_id="u1", username="test-u1", role="customer", session_id_hash="test")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as http:
        # ── 第 2 段：独立 API 按草稿字段创建案件，服务端重新核验事实并签发授权 ──
        prepared = await http.post("/api/refund-cases", json={
            "conversation_id": draft["conversation_id"],
            "order_id": draft["order_id"],
            "order_item_id": draft["order_item_id"],
            "description": draft["description"],
            "reason_code": "quality_issue",
        })
        assert prepared.status_code == 200, prepared.text
        case = prepared.json()
        assert case["status"] == "awaiting_evidence"
        assert case["order_item_id"] == item_id
        assert case["conversation_id"] == cid

        # 凭证上传（同一服务、同一授权令牌）
        await refund_api.service.save_evidence(
            "u1", case["case_id"], case["authorization"], cid,
            id="evidence-closed-loop", storage_path="unused", media_type="image/png",
            byte_size=8, sha256="c" * 64)

        previewed = await http.post(f"/api/refund-cases/{case['case_id']}/preview")
        assert previewed.status_code == 200, previewed.text
        preview = previewed.json()
        assert preview["status"] == "awaiting_confirmation"
        assert preview["approved_amount"] == "25.00"

        # ── 第 3 段：独立写 API 凭一次性令牌 + 严格布尔确认完成写入 ──
        confirmed = await http.post(f"/api/refund-cases/{case['case_id']}/confirm", json={
            "authorization": preview["authorization"],
            "payload_hash": preview["payload_hash"],
            "decision_id": preview["decision_id"],
            "confirmed": True,
        })
        assert confirmed.status_code == 200, confirmed.text
        result = confirmed.json()
        assert result["status"] == "refunded"
        assert result["operation_id"]

    # ── 回到会话图：只读"退款进度"查询应看到同一案件已完成 ──
    status_reply = await refund_flow.refund_status_reply({"order_id": draft["order_id"]})
    assert "退款已经完成" in status_reply["answer"]
    assert case["case_id"] in status_reply["answer"]