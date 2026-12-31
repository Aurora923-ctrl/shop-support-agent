"""状态字段归属契约：每个字段必须声明为瞬态（入口复位）或跨轮保留，防止新增字段漏清零串轮。"""
from app.graph.runtime import _graph_input
from app.graph.state import ConversationState, PERSISTENT_KEYS, TRANSIENT_DEFAULTS


def test_every_state_field_is_declared_exactly_once():
    fields = set(ConversationState.__annotations__)
    transient, persistent = set(TRANSIENT_DEFAULTS), set(PERSISTENT_KEYS)

    assert not (transient & persistent), f"既瞬态又跨轮: {transient & persistent}"
    assert transient | persistent == fields, (
        f"未声明归属: {fields - transient - persistent}; "
        f"声明了不存在的字段: {(transient | persistent) - fields}")


def test_key_boundaries_stay_where_they_belong():
    assert {"answer", "evidence", "execution_route", "trace"} <= set(TRANSIENT_DEFAULTS)
    assert {"ticket_draft", "ticket_flow_status", "presales_flow_status",
            "diagnostic_case", "active_flow"} <= set(PERSISTENT_KEYS)


def test_graph_input_resets_every_transient_field_and_keeps_persistent_ones_out():
    graph_input = _graph_input("u1", "你好", 1, 10, "", 0)

    for key, default in TRANSIENT_DEFAULTS.items():
        assert graph_input[key] == default(), f"{key} 没有被入口复位"
    assert "active_flow" not in graph_input  # 跨轮保留，入口不覆盖
    for key in ("ticket_draft", "ticket_flow_status", "presales_flow_status", "diagnostic_case"):
        assert key not in graph_input


def test_two_consecutive_turns_do_not_leak_previous_output_channels():
    # 上一轮留下的状态（含瞬态脏数据 + 跨轮流程状态）
    previous = {
        "ticket_flow_status": "awaiting_fields",
        "active_flow": "ticket",
        "answer": "上一轮答复",
        "evidence": "上一轮证据",
        "execution_route": "policy_search",
        "direct_query_eligible": True,
        "suggested_actions": [{"type": "transfer_human"}],
        "trace": {"route": "policy_search"},
    }

    # 新一轮入口输入与旧状态合并（模拟 checkpointer：入口未提供的键保持旧值）
    merged = {**previous, **_graph_input("u1", "那算了", 1, 11, "", 0)}

    for key in ("answer", "evidence", "execution_route", "direct_query_eligible",
                "suggested_actions"):
        assert merged[key] == TRANSIENT_DEFAULTS[key](), f"{key} 跨轮串味"
    assert merged["trace"] is None
    # 跨轮流程状态与前台所有权不被入口清掉
    assert merged["ticket_flow_status"] == "awaiting_fields"
    assert merged["active_flow"] == "ticket"