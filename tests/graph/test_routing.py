import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.graph.routing import (
    route_by_request,
    route_evidence_gate,
    route_presales_prepare,
    route_presales_search,
    should_continue,
)


def test_text_to_sql_prepare_always_uses_generator_entrypoint(monkeypatch):
    assert route_presales_prepare({
        "presales_flow_status": "filters_ready",
        "presales_parse_status": "ready",
        "entities": {"aggregate_fn": "avg"},
    }) == "search"


@pytest.mark.parametrize("kind,expected", [
    ("products", "recommend"),
    ("aggregate", "aggregate"),
])
def test_text_to_sql_result_kind_selects_correct_downstream(kind, expected):
    assert route_presales_search({
        "presales_flow_status": "candidates_ready",
        "presales_sql_result_kind": kind,
        "presales_candidates": [{"product_id": "P1"}],
    }) == expected


def test_text_to_sql_clarification_and_failure_do_not_become_empty():
    assert route_presales_search({
        "presales_flow_status": "filters_ready",
        "presales_parse_status": "needs_clarification",
        "presales_candidates": [],
    }) == "clarify"
    assert route_presales_search({
        "presales_flow_status": "query_invalid",
        "presales_candidates": [],
    }) == "failed"


@pytest.mark.parametrize("route", [
    "order_status_lookup", "logistics_status_lookup", "ticket_status_lookup",
    "create_ticket", "transfer_human", "complaint", "refund_status_lookup",
    "policy_search", "refund_application_prepare", "after_sales_status_lookup",
    "repair_or_warranty", "add_to_cart", "product_knowledge",
    "product_recommendation", "business_fallback", "chitchat", "clarify",
])
def test_route_by_request_accepts_only_canonical_execution_routes(route):
    assert route_by_request({"execution_route": route}) == route


def test_route_by_request_fails_closed_for_missing_or_retired_route():
    assert route_by_request({"execution_route": "submit_refund"}) == "clarify"
    assert route_by_request({}) == "clarify"


@pytest.mark.parametrize("text", [
    "我的猫爬架坏了能保修吗",
    "换货怎么处理",
    "订单1001的退款进度到哪了",
])
def test_rule_cancellation_is_limited_to_ticket_wait_state(text):
    from app.core.rule_router import is_ticket_cancel

    assert not is_ticket_cancel(text)
    assert is_ticket_cancel("取消建单")


def test_evidence_gate_when_agentic_disabled(monkeypatch):
    monkeypatch.setattr(settings, "agentic_rag_enabled", False)
    assert route_evidence_gate({"evidence_strong": True}) == "strong"
    assert route_evidence_gate({"evidence_strong": False}) == "weak"
    assert route_evidence_gate({}) == "weak"


def test_should_continue_stops_when_no_tool_calls():
    state = {"messages": [AIMessage("答完了")], "steps": 1, "tokens_used": 0}
    assert should_continue(state) == "stop"


def test_should_continue_continues_on_tool_calls():
    ai = AIMessage("", tool_calls=[{"name": "query_order", "args": {}, "id": "1"}])
    state = {"messages": [ai], "steps": 1, "tokens_used": 0}
    assert should_continue(state) == "continue"


def test_should_continue_stops_on_step_cap():
    ai = AIMessage("", tool_calls=[{"name": "query_order", "args": {}, "id": "1"}])
    state = {"messages": [ai], "steps": settings.max_agent_steps, "tokens_used": 0}
    assert should_continue(state) == "stop"


def test_token_花销不再当停止条件():
    # 环里只按步数封顶。token 记账继续走(进 trace、用于成本观测统计),但不参与判断:
    # 混在这里卡,阈值估偏一次就把整条工具链掐断,而且掐在模型已经决定调工具之后
    ai = AIMessage("", tool_calls=[{"name": "query_order", "args": {}, "id": "1"}])
    state = {"messages": [ai], "steps": 1, "tokens_used": 10_000_000}
    assert should_continue(state) == "continue"
