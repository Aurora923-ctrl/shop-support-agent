"""唯一前台流程（active_flow）：多流程等待态共存时，取消命令只作用于当前前台流程。"""
import pytest

from app.core import rule_router
from app.graph.active_flow import derive_active_flow, track_active_flow
from app.graph.build import build_graph


def test_ticket_waiting_claims_foreground():
    assert derive_active_flow("", {"ticket_flow_status": "awaiting_fields"}) == "ticket"


def test_presales_takeover_overrides_stale_ticket():
    assert derive_active_flow("ticket", {"presales_flow_status": "awaiting_preferences"}) == "presales"


def test_terminal_status_releases_foreground_only_for_its_owner():
    assert derive_active_flow("presales", {"presales_flow_status": "recommended"}) == ""
    # 售前结束不能把工单的前台资格清掉
    assert derive_active_flow("ticket", {"presales_flow_status": "recommended"}) == "ticket"


def test_non_flow_updates_keep_foreground():
    assert derive_active_flow("ticket", {"answer": "你好", "trace": {"a": 1}}) == "ticket"


@pytest.mark.asyncio
async def test_wrapper_writes_active_flow_from_node_output():
    async def node(state):
        return {"presales_flow_status": "awaiting_preferences"}

    out = await track_active_flow(node)(
        {"ticket_flow_status": "awaiting_fields", "active_flow": "ticket"})
    assert out["active_flow"] == "presales"


@pytest.mark.asyncio
async def test_wrapper_writes_empty_active_flow_when_idle():
    async def node(state):
        return {"answer": "你好"}

    out = await track_active_flow(node)({"ticket_flow_status": "idle"})
    assert out["active_flow"] == ""


def test_cancel_acts_on_current_foreground_not_stale_flow():
    state = {
        "ticket_flow_status": "awaiting_fields",
        "presales_flow_status": "awaiting_preferences",
        "active_flow": "presales",
    }
    assert rule_router.match("算了", state) == (
        "product_recommendation", "presales_cancel_command")


def test_regression_ticket_fields_then_presales_clarify_cancel_targets_presales():
    """回归：工单还差字段 → 用户转去导购进入澄清 → 说“算了”只结束售前澄清，不再误取消工单。"""
    state = {"ticket_flow_status": "awaiting_fields", "active_flow": "ticket"}
    updates = {"presales_flow_status": "awaiting_preferences"}
    state["active_flow"] = derive_active_flow(state["active_flow"], updates)
    state.update(updates)

    assert state["active_flow"] == "presales"
    assert rule_router.match("算了", state) == (
        "product_recommendation", "presales_cancel_command")


def test_missing_active_flow_does_not_match_cancel():
    assert rule_router.match("取消", {"ticket_flow_status": "awaiting_fields"}) is None
    assert rule_router.match("取消", {"presales_flow_status": "awaiting_preferences"}) is None


def test_all_graph_nodes_are_registered_through_active_flow_wrapper():
    graph = build_graph()
    for name in ("route_request", "prepare_ticket", "prepare_presales_query",
                 "prepare_cart_confirmation", "after_sales_entry", "log"):
        fn = graph.nodes[name].bound.afunc
        assert getattr(fn, "_tracks_active_flow", False), f"{name} 未经过 track_active_flow 包装"