"""Text-to-SQL 聚合结果的固定模板及唯一入口路由。"""
import pytest
from app.graph import presales_flow as ps
from app.graph.routing import route_presales_prepare


@pytest.mark.asyncio
async def test_average_reply_uses_validated_aggregate():
    out = await ps.presales_aggregate_reply({"presales_sql_aggregate": {
        "fn": "avg", "field": "price", "count": 3, "value": 100.5}})
    assert "3 款" in out["answer"] and "平均价格为 ¥100.50" in out["answer"]
    assert out["trace"]["presales_aggregate"]["source"] == "text_to_sql"


@pytest.mark.asyncio
async def test_count_reply_uses_fixed_template():
    out = await ps.presales_aggregate_reply({"presales_sql_aggregate": {
        "fn": "count", "field": "product_id", "count": 2, "value": 2}})
    assert "共 2 款" in out["answer"]


@pytest.mark.asyncio
async def test_empty_aggregate_does_not_invent_value():
    out = await ps.presales_aggregate_reply({"presales_sql_aggregate": {
        "fn": "avg", "field": "price", "count": 0, "value": None}})
    assert "没有找到" in out["answer"] and "可计算的统计值" in out["answer"]
    assert out["presales_flow_status"] == "no_candidate"


def test_natural_language_filter_and_stats_always_use_text_to_sql():
    state = {"execution_route": "product_recommendation", "entities": {"aggregate_fn": "avg"},
             "presales_flow_status": "filters_ready", "presales_parse_status": "ready"}
    assert route_presales_prepare(state) == "search"


def test_cart_selection_uses_fixed_id_lookup_entry():
    state = {"execution_route": "add_to_cart", "presales_flow_status": "filters_ready",
             "presales_parse_status": "ready"}
    assert route_presales_prepare(state) == "search"
