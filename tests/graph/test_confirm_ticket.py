"""Graph-level regressions for the deterministic ticket workflow."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph import nodes
from app.graph.build import build_graph
from app.graph.runtime import _graph_input


@pytest.fixture()
def wired(monkeypatch):

    async def fake_task(query, history="", workflow_state=""):
        from app.core.route_classifier import RouteProposal
        return RouteProposal(execution_route="create_ticket")

    async def only_builtin():
        from app.tools import registry
        return registry.builtin_specs()

    class NoTicketModel:
        def bind_tools(self, tools):
            raise AssertionError("deterministic ticket flow must not call main_agent")

    created = []
    audits = []

    async def fake_create(cid, desc, ticket_type, idempotency_key=None, **kwargs):
        created.append((cid, desc, ticket_type, idempotency_key))
        return f"T-EVAL-{len(created):03d}"

    async def fake_audit(**kwargs):
        audits.append(kwargs)

    async def no_append(*args, **kwargs):
        return 1

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_task)
    monkeypatch.setattr(nodes.registry, "get_all_specs", only_builtin)
    monkeypatch.setattr(nodes.repository, "create_ticket", fake_create)
    monkeypatch.setattr(nodes.engine.repository, "insert_tool_audit", fake_audit)
    monkeypatch.setattr(nodes.repository, "append_message", no_append)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kwargs: NoTicketModel())
    return created, audits


def _graph_input_for(message: str, msg_id: int = 1):
    return _graph_input("u1", message, 1, msg_id, "", 0)


async def test_confirm_true_creates_one_ticket_without_model(wired):
    created, audits = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-confirm"}}

    pending = await graph.ainvoke(
        _graph_input_for("我的智能猫砂盆漏电，帮我建售后工单"), config)

    assert pending["__interrupt__"][0].value == {
        "type": "confirm_ticket",
        "preview": {"ticket_type": "售后", "description": "智能猫砂盆漏电"},
    }
    assert created == []

    state = await graph.ainvoke(Command(resume={"confirmed": True}), config)

    assert created == [(1, "智能猫砂盆漏电", "售后", "ticket:1:1:0")]
    assert state["answer"] == "已为您创建工单，工单号是 T-EVAL-001，请留意后续联系。"
    assert state["ticket_flow_status"] == "completed"
    assert any(row["status"] == "成功" for row in audits)


async def test_cancel_is_a_hard_no_write(wired):
    created, audits = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-cancel"}}

    await graph.ainvoke(
        _graph_input_for("猫爬架损坏，帮我建售后工单"), config)
    state = await graph.ainvoke(Command(resume={"confirmed": False}), config)

    assert created == []
    assert state["answer"] == "已取消，本次不会创建工单。"
    assert any(row["status"] == "权限拒绝" for row in audits)


async def test_invalid_resume_value_cannot_authorize_write(wired):
    created, audits = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-invalid-resume"}}

    await graph.ainvoke(
        _graph_input_for("猫爬架损坏，帮我建售后工单"), config)
    state = await graph.ainvoke(Command(resume="1001"), config)

    assert created == []
    assert state["answer"] == "确认信息无效，本次不会创建工单。"
    assert any(row["status"] == "权限拒绝" for row in audits)


async def test_string_true_is_not_valid_confirmation(wired):
    created, _ = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-string-confirm"}}

    await graph.ainvoke(
        _graph_input_for("猫爬架损坏，帮我建售后工单"), config)
    state = await graph.ainvoke(Command(resume={"confirmed": "true"}), config)

    assert created == []
    assert state["answer"] == "确认信息无效，本次不会创建工单。"


async def test_repeated_resume_after_completion_has_no_second_side_effect(wired):
    created, _ = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-repeat-resume"}}

    await graph.ainvoke(
        _graph_input_for("猫爬架损坏，帮我建售后工单"), config)
    await graph.ainvoke(Command(resume={"confirmed": True}), config)
    repeated = await graph.ainvoke(Command(resume={"confirmed": True}), config)

    assert len(created) == 1
    assert repeated["ticket_no"] == "T-EVAL-001"


async def test_missing_description_is_merged_on_next_turn(wired):
    created, _ = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-clarify"}}

    first = await graph.ainvoke(
        _graph_input_for("帮我建一个售后工单"), config)
    assert "__interrupt__" not in first
    assert first["ticket_flow_status"] == "awaiting_fields"
    assert first["answer"] == "请补充一下具体遇到的问题，我再为您登记工单。"

    second = await graph.ainvoke(
        _graph_input_for("猫砂盆漏电", msg_id=2), config)
    assert second["__interrupt__"][0].value["preview"] == {
        "ticket_type": "售后",
        "description": "猫砂盆漏电",
    }

    state = await graph.ainvoke(Command(resume={"confirmed": True}), config)
    assert created == [(1, "猫砂盆漏电", "售后", "ticket:1:1:0")]
    assert state["ticket_created"] is True


async def test_product_failure_infers_aftersales_without_type_question(wired):
    created, _ = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-infer-type"}}

    pending = await graph.ainvoke(
        _graph_input_for("猫砂盆坏了，帮我登记工单"), config)

    assert pending["__interrupt__"][0].value["preview"] == {
        "ticket_type": "售后",
        "description": "猫砂盆坏了",
    }
    assert created == []


async def test_ticket_backend_failure_reports_unknown_result_without_success(
        wired, monkeypatch):
    created, _ = wired

    async def fail_create(*args, **kwargs):
        raise TimeoutError("ticket backend timed out")

    from app.db import repository

    monkeypatch.setattr(repository, "create_ticket", fail_create)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-backend-timeout"}}

    await graph.ainvoke(
        _graph_input_for("猫爬架损坏，帮我建售后工单"), config)
    state = await graph.ainvoke(Command(resume={"confirmed": True}), config)

    assert created == []
    assert state["ticket_created"] is False
    assert state["ticket_flow_status"] == "failed"
    assert "无法确认工单是否创建成功" in state["answer"]
    assert "工单号是" not in state["answer"]


async def test_ticket_execution_exception_reports_unknown_result(wired, monkeypatch):
    async def raise_execution_error(*args, **kwargs):
        raise RuntimeError("tool execution failed before returning a result")

    async def no_committed_ticket(*args, **kwargs):
        return None

    from app.db import repository

    monkeypatch.setattr(nodes.engine, "execute_tool_call", raise_execution_error)
    monkeypatch.setattr(repository, "get_ticket_by_idempotency_key", no_committed_ticket)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-execution-exception"}}

    await graph.ainvoke(_graph_input_for("猫爬架损坏，帮我建售后工单"), config)
    state = await graph.ainvoke(Command(resume={"confirmed": True}), config)

    assert state["ticket_created"] is False
    assert state["ticket_flow_status"] == "failed"
    assert state["ticket_error"] == "ticket_result_unavailable"
    assert "无法确认工单是否创建成功" in state["answer"]


async def test_conjoined_issue_description_creates_one_ticket(wired):
    created, _ = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-conjoined-issue"}}

    first = await graph.ainvoke(
        _graph_input_for("猫砂盆漏电和无法联网，帮我登记售后工单"),
        config,
    )
    description = "猫砂盆漏电和无法联网"
    assert first["__interrupt__"][0].value["preview"]["description"] == description

    first_done = await graph.ainvoke(Command(resume={"confirmed": True}), config)
    assert created == [(1, description, "售后", "ticket:1:1:0")]
    assert first_done["ticket_flow_status"] == "completed"
    assert first_done.get("suggested_actions", []) == []


async def test_explicit_multi_ticket_request_requires_primary_issue_selection(wired):
    created, _ = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "ticket-explicit-multiple"}}

    clarification = await graph.ainvoke(
        _graph_input_for("猫砂盆漏电、猫爬架损坏，帮我分别登记两个售后工单"),
        config,
    )

    assert clarification["ticket_flow_status"] == "awaiting_fields"
    assert clarification["ticket_missing_fields"] == ["description", "single_issue_selection"]
    assert "优先处理哪一项" in clarification["answer"]
    assert created == []

    preview = await graph.ainvoke(
        _graph_input_for("猫爬架损坏", msg_id=2), config)
    assert preview["__interrupt__"][0].value["preview"]["description"] == "猫爬架损坏"

    completed = await graph.ainvoke(Command(resume={"confirmed": True}), config)
    assert created == [(1, "猫爬架损坏", "售后", "ticket:1:1:0")]
    assert completed["ticket_flow_status"] == "completed"


async def test_transfer_human_does_not_create_ticket(wired):
    created, _ = wired
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "handoff"}}

    state = await graph.ainvoke(_graph_input_for("我要转人工客服"), config)

    assert "__interrupt__" not in state
    assert created == []
    assert state["suggested_actions"] == [{"type": "transfer_human"}]
    assert "不会自动创建工单" in state["answer"]
