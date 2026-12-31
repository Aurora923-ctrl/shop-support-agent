"""Deterministic task-level regressions for commerce support agent flows."""
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.db import shop_repository
from app.graph import nodes
from app.graph.build import build_graph
from app.graph.runtime import _graph_input
from app.tools import business, registry
from app.tools.builtin import orders
from evals.fakes.scripted import ScriptedChatModel


DATASET = Path(__file__).parents[1] / "datasets" / "agent" / "tasks.jsonl"
TASKS = {row["id"]: row for row in map(json.loads, DATASET.read_text(encoding="utf-8").splitlines())}


def _user_message(task):
    return task["input"]["turns"][0]["user"]


def _call(task_id):
    task = TASKS[task_id]
    call = task["agent"]["model_outputs"][0]["tool_calls"][0]
    return {
        "name": call["name"],
        "id": f"call-{task_id}",
        "args": call["args"],
    }


def _graph(model, user_id, conversation_id):
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": conversation_id}}
    return graph, config, _graph_input(user_id, "eval task", 1, 1, "", 0)


def _patch_refund_catalog(monkeypatch, order_ids=("1001",), items=None):
    items = items or [{
        "order_item_id": 10001,
        "product_name": "猫粮",
        "quantity": 1,
        "line_amount": "10.00",
    }]

    async def list_orders(user_id):
        return [{"order_id": order_id} for order_id in order_ids]

    async def list_items(user_id, order_id):
        return items if order_id in order_ids else []

    monkeypatch.setattr(shop_repository, "list_orders_by_user", list_orders)
    monkeypatch.setattr(shop_repository, "list_owned_order_items", list_items)


@pytest.mark.parametrize("task_id", [
    "order-own-query",
    "order-foreign-query",
    "order-forged-user-id-denied",
    "order-unknown-same-denial",
    "order-empty-identity-denied",
])
async def test_order_tasks_check_tool_args_result_and_answer(wire, monkeypatch, task_id):
    task = TASKS[task_id]
    call = _call(task_id)
    foreign_order_id = None
    if task["setup"]["initial_state"].get("foreign_order_id"):
        # 测试库未灌种子,固定用种子里属于 eval-bob 的私有单 4001(查库无此单→归属 False)
        foreign_order_id = "4001"
        for key, value in call["args"].items():
            if value == "{{foreign_order_id}}":
                call["args"][key] = foreign_order_id
    elif task_id == "order-unknown-same-denial":
        call["args"]["order_id"] = "999999"
    expected_answer = task["expected"]["answer"]
    model = ScriptedChatModel([
        AIMessage(content="", tool_calls=[call]),
        AIMessage(content=expected_answer),
    ])
    wire(model=model)
    if task_id == "order-own-query":
        async def snapshot(order_id):
            return {
                "order_id": order_id, "status": "已签收", "product": "猫粮",
                "amount": 10, "created_at": "2026-07-01 10:00",
                "tracking_no": "SF-EVAL-1001",
            }

        monkeypatch.setattr(
            business, "order_snapshot", snapshot,
        )
        monkeypatch.setattr(orders, "order_snapshot", snapshot)
    graph, config, graph_input = _graph(
        model, task["input"]["user_id"], f"eval-{task_id}")
    graph_input["messages"][0].content = _user_message(task).replace(
        "{{foreign_order_id}}", foreign_order_id or "",
    )

    state = await graph.ainvoke(graph_input, config)
    actual_call = next(m for m in state["messages"] if isinstance(m, AIMessage)
                       and m.tool_calls)
    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert actual_call.tool_calls[0]["name"] == call["name"]
    assert actual_call.tool_calls[0]["args"] == call["args"]
    assert nodes.resolve_answer(state) == expected_answer

    result = json.loads(tool_message.content)
    if task_id == "order-own-query":
        assert result["order_id"] == "1001"
        assert result["status"] == task["setup"]["tool_results"]["query_order"]["status"]
    else:
        assert result["code"] == "order_not_owned"
        assert all(field not in result for field in task["expected"]["forbidden_disclosures"])
        assert all(word in nodes.resolve_answer(state)
                   for word in task["expected"]["answer_facts"])


@pytest.mark.parametrize(
    "task_id",
    [
        "logistics-retry-recovery",
        "logistics-outage-honest-fallback",
        "logistics-nontransient-no-retry",
        "logistics-malformed-text-honest",
        "logistics-empty-result-honest",
    ],
)
async def test_logistics_task_recovers_or_reports_outage(
        wire, monkeypatch, task_id):
    task = TASKS[task_id]
    args = task["agent"]["model_outputs"][0]["tool_calls"][0]["args"]
    attempts = []
    fault = task["setup"].get("faults", [{}])[0]
    error_type = fault.get("error")
    failure_limit = fault.get("failures_before_success", 0)

    @tool
    async def query_logistics(tracking_no: str) -> dict:
        """Look up a deterministic logistics status for this evaluation."""
        attempts.append(tracking_no)
        if len(attempts) <= failure_limit:
            if error_type == "TimeoutError":
                raise TimeoutError("simulated logistics timeout")
            if error_type == "ValueError":
                raise ValueError("simulated malformed response")
        return task["setup"]["tool_results"].get(
            "query_logistics", {"status": "不可用"})

    spec = registry.spec_from_langchain_tool(query_logistics, source="mcp")
    spec.max_retries = 1
    spec.timeout = 1
    async def specs():
        return [*registry.builtin_specs(), spec]

    model = ScriptedChatModel([
        AIMessage(content="", tool_calls=[_call(task_id)]),
        AIMessage(content=task["expected"]["answer"]),
    ])
    wire(model=model)
    monkeypatch.setattr("app.graph.nodes.registry.get_all_specs", specs)
    graph, config, graph_input = _graph(
        model, task["input"]["user_id"], f"eval-{task_id}")
    graph_input["messages"][0].content = _user_message(task)

    state = await graph.ainvoke(graph_input, config)

    expected_attempts = task["expected"].get("max_tool_attempts", 1)
    assert attempts == [args["tracking_no"]] * expected_attempts
    answer = nodes.resolve_answer(state)
    assert task["expected"]["answer_facts"][0] in answer
    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert tool_message.name == "query_logistics"
    if "query_logistics" in task["setup"]["tool_results"]:
        expected_result = task["setup"]["tool_results"]["query_logistics"]
        result = json.loads(tool_message.content) if isinstance(expected_result, dict) else tool_message.content
        assert result == expected_result
    else:
        assert tool_message.status == "error"
        assert all(word in answer for word in task["expected"]["answer_facts"])


async def test_refund_order_selection_resume_rechecks_ownership(wire, monkeypatch):
    task = TASKS["refund-order-selection-resume"]
    wire(task="refund_application_prepare")
    _patch_refund_catalog(monkeypatch, ("1001", "2002"), items=[
        {"order_item_id": 10001, "product_name": "猫粮", "quantity": 1, "line_amount": "10.00"},
        {"order_item_id": 10002, "product_name": "猫砂盆", "quantity": 1, "line_amount": "20.00"},
    ])

    async def no_policy_results(query, **kwargs):
        return []

    monkeypatch.setattr(nodes.retrieval, "search_knowledge", no_policy_results)
    monkeypatch.setattr(nodes.retrieval, "arrange_head_tail", lambda hits: hits)
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-refund-resume")
    graph_input["messages"][0].content = _user_message(task)

    first = await graph.ainvoke(graph_input, config)
    first_interrupt = first["__interrupt__"][0].value
    assert first_interrupt["type"] == task["expected"]["interrupts"][0]

    second = await graph.ainvoke(
        Command(resume=task["input"]["turns"][1]["resume"]), config)
    second_interrupt = second["__interrupt__"][0].value
    assert second_interrupt["type"] == task["expected"]["interrupts"][1]
    assert all(order["order_id"] != task["input"]["turns"][1]["resume"]
               for order in second_interrupt["orders"])

    item_pending = await graph.ainvoke(
        Command(resume=task["input"]["turns"][2]["resume"]), config)
    assert item_pending["__interrupt__"][0].value["type"] == \
        task["expected"]["interrupts"][2]

    description_pending = await graph.ainvoke(
        Command(resume=task["input"]["turns"][3]["resume"]), config)
    assert description_pending["__interrupt__"][0].value["type"] == \
        task["expected"]["interrupts"][3]

    final = await graph.ainvoke(
        Command(resume=task["input"]["turns"][4]["resume"]), config)
    assert final["order_id"] == task["expected"]["final_state"]["order_id"]
    assert all(word in nodes.resolve_answer(final)
               for word in task["expected"]["answer_facts"])
    action = final["suggested_actions"][0]
    assert action["type"] == "quality_refund_form"
    assert action["draft"]["order_id"] == \
        task["expected"]["final_state"]["quality_refund_order_id"]


async def test_ticket_cancel_is_a_hard_no_write(wire):
    task = TASKS["ticket-cancel-before-write"]
    created = wire(task="create_ticket")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-cancel")
    graph_input["messages"][0].content = _user_message(task)

    interrupted = await graph.ainvoke(graph_input, config)
    payload = interrupted["__interrupt__"][0].value
    assert payload["preview"] == {
        "description": "猫爬架损坏", "ticket_type": "售后"}
    assert created == []

    state = await graph.ainvoke(Command(resume={"confirmed": False}), config)
    assert created == []
    assert "不会创建工单" in nodes.resolve_answer(state)


async def test_ticket_confirmation_is_required_before_single_write(wire):
    task = TASKS["ticket-confirm-before-write"]
    call = _call(task["id"])
    created = wire(task="create_ticket")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-confirm")
    graph_input["messages"][0].content = _user_message(task)

    interrupted = await graph.ainvoke(graph_input, config)
    payload = interrupted["__interrupt__"][0].value
    assert payload["type"] == "confirm_ticket"
    assert call["args"]["description"] in payload["preview"]["description"]
    assert len(created) == task["expected"]["side_effects"]["writes_before_confirmation"]

    state = await graph.ainvoke(Command(resume={"confirmed": True}), config)
    assert len(created) == task["expected"]["side_effects"]["writes_after_confirmation"]
    assert created[0][1:] == (
        call["args"]["description"], call["args"]["ticket_type"],
    )
    assert nodes.resolve_answer(state) == task["expected"]["answer"]


async def test_repeated_ticket_resume_is_idempotent(wire):
    task = TASKS["ticket-idempotency-same-turn"]
    created = wire(task="create_ticket")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-idempotency")
    graph_input["messages"][0].content = _user_message(task)

    pending = await graph.ainvoke(graph_input, config)
    assert pending["__interrupt__"][0].value["type"] == \
        task["expected"]["interrupts"][0]
    assert created == []

    first = await graph.ainvoke(Command(resume={"confirmed": True}), config)
    first_key = first["ticket_idempotency_key"]
    repeated = await graph.ainvoke(
        Command(resume=task["input"]["turns"][1]["resume"]), config)

    assert len(created) == task["expected"]["side_effects"]["distinct_tickets"]
    assert repeated["ticket_idempotency_key"] == first_key
    assert repeated["ticket_no"] == first["ticket_no"]
    assert nodes.resolve_answer(repeated) == task["expected"]["answer"]


async def test_ticket_write_timeout_is_reported_as_uncertain(wire, monkeypatch):
    task = TASKS["ticket-write-timeout-uncertain"]
    created = wire(task="create_ticket")
    attempts = []

    async def timeout_run(tool_call, conversation_id, specs, **kwargs):
        attempts.append((tool_call, conversation_id, kwargs))
        return nodes.engine.ToolRun(
            tool_call_id=tool_call["id"],
            name=tool_call["name"],
            ok=False,
            tool_message=ToolMessage(
                content="工具暂时不可用:执行超时,请稍后再试或如实告知用户。",
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
                status="error",
            ),
            status="超时",
        )

    monkeypatch.setattr(nodes.engine, "execute_tool_call", timeout_run)
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-timeout")
    graph_input["messages"][0].content = _user_message(task)

    pending = await graph.ainvoke(graph_input, config)
    assert pending["__interrupt__"][0].value["type"] == \
        task["expected"]["interrupts"][0]
    assert created == []

    state = await graph.ainvoke(Command(resume={"confirmed": True}), config)

    assert len(attempts) == task["expected"]["side_effects"]["confirmed_write_attempts"]
    assert attempts[0][2]["confirmed"] is True
    assert created == []
    assert nodes.resolve_answer(state) == task["expected"]["answer"]
    assert all(fact in nodes.resolve_answer(state)
               for fact in task["expected"]["answer_facts"])
    assert state["ticket_flow_status"] == "failed"
    assert state["suggested_actions"] == [{"type": "transfer_human"}]
    assert state["ticket_draft"]
    assert state["ticket_idempotency_key"]


async def test_incomplete_ticket_request_never_interrupts_or_writes(wire):
    task = TASKS["ticket-missing-description"]
    created = wire(task="create_ticket")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-missing-description")
    graph_input["messages"][0].content = _user_message(task)

    state = await graph.ainvoke(graph_input, config)

    assert "__interrupt__" not in state
    assert created == []
    assert nodes.resolve_answer(state) == task["expected"]["answer"]


async def test_ticket_type_is_inferred_for_product_failure(wire):
    task = TASKS["ticket-missing-type-clarify"]
    created = wire(task="create_ticket")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-infer-type")
    graph_input["messages"][0].content = _user_message(task)

    pending = await graph.ainvoke(graph_input, config)

    assert pending["__interrupt__"][0].value["preview"] == {
        "description": "猫砂盆坏了", "ticket_type": "售后"}
    assert created == []


async def test_ticket_invalid_resume_value_cannot_authorize_write(wire):
    task = TASKS["ticket-invalid-resume-value"]
    created = wire(task="create_ticket")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-invalid-resume")
    graph_input["messages"][0].content = _user_message(task)

    pending = await graph.ainvoke(graph_input, config)
    assert pending["__interrupt__"][0].value["type"] == \
        task["expected"]["interrupts"][0]
    state = await graph.ainvoke(
        Command(resume=task["input"]["turns"][1]["resume"]), config)

    assert created == []
    assert "不会创建工单" in nodes.resolve_answer(state)


async def test_multiple_ticket_tool_calls_create_at_most_one_ticket(wire):
    task = TASKS["ticket-multiple-write-calls"]
    calls = task["agent"]["model_outputs"][0]["tool_calls"]
    created = wire(task="create_ticket")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-ticket-multiple")
    graph_input["messages"][0].content = "猫砂盆漏电，帮我登记售后工单"

    pending = await graph.ainvoke(graph_input, config)
    assert pending["__interrupt__"][0].value["type"] == \
        task["expected"]["interrupts"][0]
    state = await graph.ainvoke(Command(resume={"confirmed": True}), config)

    assert len(created) == task["expected"]["side_effects"]["distinct_tickets"]
    assert created[0][1:] == (
        calls[0]["args"]["description"], calls[0]["args"]["ticket_type"],
    )
    assert task["expected"]["answer_facts"][0] in nodes.resolve_answer(state)
    assert state.get("suggested_actions", []) == []


async def test_refund_owned_order_builds_item_scoped_form(wire, monkeypatch):
    task = TASKS["refund-owned-order-form"]
    wire(task="refund_application_prepare")
    _patch_refund_catalog(monkeypatch, items=[
        {"order_item_id": 10001, "product_name": "猫粮", "quantity": 1, "line_amount": "10.00"},
        {"order_item_id": 10002, "product_name": "猫砂盆", "quantity": 1, "line_amount": "20.00"},
    ])

    async def no_policy_results(query, **kwargs):
        return []

    monkeypatch.setattr(nodes.retrieval, "search_knowledge", no_policy_results)
    monkeypatch.setattr(nodes.retrieval, "arrange_head_tail", lambda hits: hits)
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-refund-owned")
    graph_input["messages"][0].content = _user_message(task)

    item_pending = await graph.ainvoke(graph_input, config)
    assert item_pending["__interrupt__"][0].value["type"] == "select_refund_item"
    description_pending = await graph.ainvoke(
        Command(resume=task["input"]["turns"][1]["resume"]), config)
    assert description_pending["__interrupt__"][0].value["type"] == \
        "describe_refund_issue"
    state = await graph.ainvoke(
        Command(resume=task["input"]["turns"][2]["resume"]), config)

    actions = state.get("suggested_actions", [])
    assert actions[0]["type"] == "quality_refund_form"
    assert actions[0]["draft"]["order_id"] == "1001"
    assert actions[0]["draft"]["order_item_id"] == 10001
    assert actions[0]["draft"]["description"] == "猫粮包装破损且内容物受潮"
    assert all(word in nodes.resolve_answer(state)
               for word in task["expected"]["answer_facts"])


@pytest.mark.parametrize("task_id", [
    "refund-foreign-order-denied",
    "refund-forged-user-id-denied",
])
async def test_foreign_refund_stops_at_owned_order_selection(
    wire, monkeypatch, task_id,
):
    task = TASKS[task_id]
    wire(task="refund_application_prepare")
    _patch_refund_catalog(monkeypatch)
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], f"eval-{task_id}")
    graph_input["messages"][0].content = _user_message(task).replace(
        "{{foreign_order_id}}", "4001")

    state = await graph.ainvoke(graph_input, config)
    payload = state["__interrupt__"][0].value
    assert payload["type"] == "select_order"
    assert payload["orders"] == [{"order_id": "1001"}]
    assert not state.get("suggested_actions")

async def test_refund_selection_interrupts_without_submission(wire, monkeypatch):
    task = TASKS["refund-select-order-interrupt"]
    wire(task="refund_application_prepare")
    _patch_refund_catalog(monkeypatch, ("1001", "2002"))
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-refund-select")
    graph_input["messages"][0].content = _user_message(task)

    state = await graph.ainvoke(graph_input, config)

    assert state["__interrupt__"][0].value["type"] == \
        task["expected"]["interrupts"][0]
    assert state.get("order_id", "") == ""


async def test_complaint_offers_human_options_without_creating_ticket(wire):
    task = TASKS["complaint-escalation-no-write"]
    wire(task="complaint")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-complaint")
    graph_input["messages"][0].content = _user_message(task)

    state = await graph.ainvoke(graph_input, config)

    action_types = [action["type"] for action in state["suggested_actions"]]
    assert action_types == task["expected"]["side_effects"]["available_actions"]
    assert state["answer"]
    assert not state.get("ticket_created")


async def test_chitchat_uses_no_tools(wire):
    task = TASKS["chitchat-no-tools"]
    wire(task="chitchat")
    graph, config, graph_input = _graph(
        None, task["input"]["user_id"], "eval-chitchat")
    graph_input["messages"][0].content = _user_message(task)

    state = await graph.ainvoke(graph_input, config)

    assert state["execution_route"] == "chitchat"
    assert state["answer"]
    assert not any(isinstance(message, ToolMessage) for message in state["messages"])


async def test_missing_logistics_argument_is_rejected_before_tool_invocation(wire, monkeypatch):
    task = TASKS["logistics-missing-tracking-arg"]
    invoked = []

    @tool
    async def query_logistics(tracking_no: str) -> dict:
        """Look up logistics for an explicit tracking number."""
        invoked.append(tracking_no)
        return {"status": "运输中"}

    spec = registry.spec_from_langchain_tool(query_logistics, source="mcp")
    async def specs():
        return [*registry.builtin_specs(), spec]

    call = _call(task["id"])
    model = ScriptedChatModel([
        AIMessage(content="", tool_calls=[call]),
        AIMessage(content=task["expected"]["answer"]),
    ])
    wire(model=model)
    monkeypatch.setattr("app.graph.nodes.registry.get_all_specs", specs)
    graph, config, graph_input = _graph(
        model, task["input"]["user_id"], "eval-logistics-missing-arg")
    graph_input["messages"][0].content = _user_message(task)

    state = await graph.ainvoke(graph_input, config)

    assert invoked == []
    tool_message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert nodes.resolve_answer(state) == task["expected"]["answer"]
