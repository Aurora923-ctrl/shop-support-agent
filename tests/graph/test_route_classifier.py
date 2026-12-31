from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from app.graph import nodes
from app.core import rule_router
from app.graph.routing import route_by_request


@pytest.mark.asyncio
async def test_exact_rule_short_circuits_context_model(monkeypatch):
    async def fail(*_args, **_kwargs):
        raise AssertionError("rule fast path must not call the context model")

    monkeypatch.setattr(nodes.route_classifier, "classify", fail)
    result = await nodes.route_request({"messages": [HumanMessage("转人工！")]})
    assert result["execution_route"] == "transfer_human"
    assert result["route_source_layer"] == "state_rule"
    assert route_by_request(result) == "transfer_human"
    assert result["trace"]["route_model_call_count"] == 0


@pytest.mark.asyncio
async def test_context_route_uses_one_result_without_second_route_mapping(monkeypatch):
    calls = []

    async def classify(query, history, workflow_state):
        calls.append((query, history, workflow_state))
        return SimpleNamespace(
            execution_route="refund_status_lookup", resolved_query="我的退款进度到哪了？",
            clarification=None, entities={}, order_id=None, ticket_no=None,
            refund_id="R1001", refund_product_mentions=None, refund_issue_quote=None,
            product_ids=None, cart_quantity=None,
        )

    monkeypatch.setattr(nodes.route_classifier, "classify", classify)
    result = await nodes.route_request({"messages": [HumanMessage("那我退款到哪了")]})
    assert len(calls) == 1
    assert calls[0][0] == "那我退款到哪了"
    assert result["execution_route"] == "refund_status_lookup"
    assert route_by_request(result) == "refund_status_lookup"
    assert result["resolved_query"] == "我的退款进度到哪了？"


@pytest.mark.asyncio
async def test_uncertain_task_is_clarified_and_never_sent_to_agent(monkeypatch):
    async def classify(*_args):
        return SimpleNamespace(
            execution_route="clarify", resolved_query="", clarification="您想查询退款进度还是申请退款？",
            entities={}, order_id=None, ticket_no=None, refund_id=None,
            refund_product_mentions=None, refund_issue_quote=None,
            product_ids=None, cart_quantity=None,
        )

    monkeypatch.setattr(nodes.route_classifier, "classify", classify)
    result = await nodes.route_request({"messages": [HumanMessage("那退款呢")]})
    assert result["execution_route"] == "clarify"
    assert route_by_request(result) == "clarify"
    reply = await nodes.script_reply(result)
    assert reply["answer"] == "您想查询退款进度还是申请退款？"


@pytest.mark.asyncio
async def test_context_model_failure_fails_closed_without_second_classifier(monkeypatch):
    calls = []

    async def fail(*_args):
        calls.append("called")
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(nodes.route_classifier, "classify", fail)
    result = await nodes.route_request({"messages": [HumanMessage("帮我看看这个问题")]})
    assert calls == ["called"]
    assert result["execution_route"] == "clarify"
    assert result["route_source_layer"] == "safe_fallback"
    assert result["trace"]["route_model_call_count"] == 1
    assert route_by_request(result) == "clarify"


def test_graph_entrypoint_skips_standalone_coreference_node():
    from app.graph.build import _builder

    view = _builder().compile().get_graph()
    assert "resolve_reference" not in view.nodes
    assert ("__start__", "route_request") in {
        (edge.source, edge.target) for edge in view.edges
    }


def test_state_rules_only_accept_cancel_when_matching_flow_is_waiting():
    assert rule_router.match("取消", {}) is None
    assert rule_router.match("取消", {
        "active_flow": "ticket", "ticket_flow_status": "awaiting_fields",
    }) == ("create_ticket", "ticket_cancel_command")
    assert rule_router.match("取消", {
        "active_flow": "presales", "presales_flow_status": "awaiting_preferences",
    }) == ("product_recommendation", "presales_cancel_command")
    assert rule_router.match("确认", {}) is None


def test_order_status_task_uses_direct_query_only_when_eligible(monkeypatch):
    from app.graph import direct_query, route_policy
    from app.config import settings

    monkeypatch.setattr(settings, "direct_query_enabled", True)
    monkeypatch.setattr(direct_query, "evaluate_direct_query", lambda _state: (True, "eligible"))
    decision = route_policy.resolve(
        execution_route="order_status_lookup", source_layer="context_router",
        reason_code="context_route:order_status_lookup", model_call_count=1,
        route_context={"entities": {"order_id": "OWN-1001"}},
    )
    assert decision.execution_route == "order_status_lookup"

    monkeypatch.setattr(direct_query, "evaluate_direct_query", lambda _state: (False, "unsupported"))
    decision = route_policy.resolve(
        execution_route="order_status_lookup", source_layer="context_router",
        reason_code="context_route:order_status_lookup", model_call_count=1,
    )
    assert decision.execution_route == "business_fallback"


def test_logistics_task_routes_to_deterministic_query_when_enabled(monkeypatch):
    from app.config import settings
    from app.graph import route_policy

    monkeypatch.setattr(settings, "direct_query_enabled", True)
    decision = route_policy.resolve(
        execution_route="logistics_status_lookup", source_layer="context_router",
        reason_code="context_route:logistics_status_lookup", model_call_count=1,
        route_context={"entities": {"order_id": "OWN-1001"}},
    )
    assert decision.execution_route == "logistics_status_lookup"
