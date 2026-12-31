"""Unit tests for stateless read-only domain services under app/services/."""
from types import SimpleNamespace
import pytest

from app.services import (
    diagnosis_read_service,
    knowledge_read_service,
    order_read_service,
    presales_read_service,
)


@pytest.mark.asyncio
async def test_order_read_service_collects_order_and_logistics_handles():
    async def fake_call_tool(name, args, cid, specs, user_id, call_id):
        if name == "query_order":
            return SimpleNamespace(ok=True, audit_id=1), {
                "order_id": "ORD1001",
                "status": "已发货",
                "tracking_no": "SF998877",
            }
        if name == "query_logistics":
            return SimpleNamespace(ok=True, audit_id=2), {
                "tracking_no": "SF998877",
                "status": "运输中",
                "current_city": "上海",
            }
        raise AssertionError(f"unexpected tool {name}")

    res = await order_read_service.fetch_order_and_logistics(
        "u1", "ORD1001", 10, include_logistics=True, specs={}, call_tool=fake_call_tool,
    )
    assert res.status == "ok"
    assert res.order["order_id"] == "ORD1001"
    assert res.logistics["tracking_no"] == "SF998877"
    assert res.handles == ["ORD1001", "SF998877"]


@pytest.mark.asyncio
async def test_order_read_service_not_owned():
    async def fake_call_tool(name, args, cid, specs, user_id, call_id):
        return SimpleNamespace(ok=True, audit_id=1), {"code": "order_not_owned"}

    res = await order_read_service.fetch_order_and_logistics(
        "u1", "ORD9999", 10, include_logistics=False, specs={}, call_tool=fake_call_tool,
    )
    assert res.status == "order_not_owned"
    assert res.handles == []


@pytest.mark.asyncio
async def test_knowledge_read_service_strong_and_handles():
    class FakeQU:
        @staticmethod
        async def understand(q):
            return {"standard": q, "expanded": ["退货"]}

    class FakeRet:
        class RetrievalUnavailable(Exception):
            def __init__(self, reason="down"):
                self.reason = reason

        @staticmethod
        async def search_knowledge(query, **kwargs):
            return [
                {
                    "id": "chunk-42",
                    "section_path": "售后/退换货",
                    "question": "拆封还能七天无理由吗",
                    "answer": "未影响二次销售可退",
                    "content_type": "faq",
                    "rerank_score": 0.95,
                    "dense_score": 0.9,
                    "bm25_score": 0.8,
                }
            ]

        @staticmethod
        def arrange_head_tail(hits):
            return hits

    class FakeSC:
        @staticmethod
        async def check_sufficient(query, ev_texts):
            return {"useful": True, "reason": "ok"}

    res = await knowledge_read_service.search_verified_knowledge(
        "拆封还能七天无理由吗",
        query_understanding_mod=FakeQU,
        retrieval_mod=FakeRet,
        selfcheck_mod=FakeSC,
    )
    assert res.status == "strong"
    assert res.evidence_strong is True
    assert res.handles == ["chunk-42"]
    assert "[1]" in res.evidence_text


@pytest.mark.asyncio
async def test_diagnosis_read_service_ambiguous_orders_never_interrupts(monkeypatch):
    async def fake_list_orders(user_id):
        return [
            {"order_id": "ORD1001", "product": "耳机A", "status": "已签收"},
            {"order_id": "ORD1002", "product": "耳机B", "status": "已签收"},
        ]

    monkeypatch.setattr(
        diagnosis_read_service.business, "list_user_orders", fake_list_orders,
    )

    res = await diagnosis_read_service.run_readonly_diagnosis(
        "u1", "我的耳机坏了怎么办", conversation_id=10,
    )
    assert res.status == "needs_order_selection"
    assert res.handles == ["ORD1001", "ORD1002"]


@pytest.mark.asyncio
async def test_presales_read_service_collects_product_handles(monkeypatch):
    async def fake_prepare(state):
        return {"presales_flow_status": "filters_ready", "presales_parse_status": "ready"}

    async def fake_search(state):
        return {
            "presales_flow_status": "candidates_ready",
            "presales_parse_status": "ready",
            "presales_sql_result_kind": "products",
            "presales_candidates": [
                {"product_id": "SKU-01", "product_name": "降噪耳机A", "price": 499, "warranty_months": 12, "stock": 20},
            ],
        }

    monkeypatch.setattr(presales_read_service.presales_flow, "prepare_presales_query", fake_prepare)
    monkeypatch.setattr(presales_read_service.presales_flow, "search_candidates", fake_search)

    res = await presales_read_service.search_presales_readonly(
        "500以内降噪耳机", conversation_id=10, user_id="u1", enrich_kb=False,
    )
    assert res.status == "ok"
    assert res.handles == ["SKU-01"]
    assert len(res.candidates) == 1
