"""Cross-case status lookup stays read-only for multi-item orders."""
import pytest
from sqlalchemy import func, select

from app.core.refund_application import RefundApplicationService
from app.db import shop_repository
from app.db.models import OrderItem, RefundCase, RefundOperation
from tests.db.test_refund_cases import _scenario


@pytest.mark.asyncio
async def test_multi_item_status_returns_all_cases_without_writes(db_session_factory):
    cid, item_id = await _scenario(db_session_factory, second_item=True)
    service = RefundApplicationService()
    first = await service.prepare("u1", cid, "R-ORDER", item_id, "咖啡机无法启动")
    async with db_session_factory() as session:
        second_id = await session.scalar(select(OrderItem.id).where(OrderItem.id != item_id))
    second = await service.prepare("u1", cid, "R-ORDER", second_id, "配件无法连接主机")

    result = await shop_repository.get_refund_status("R-ORDER")

    assert result["return_code"] == "MULTIPLE"
    assert {case["case_id"] for case in result["cases"]} == {
        first["case_id"], second["case_id"],
    }
    assert {case["case_status"] for case in result["cases"]} == {"awaiting_evidence"}
    async with db_session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(RefundCase)) == 2
        assert await session.scalar(select(func.count()).select_from(RefundOperation)) == 0
