"""最小 L1 回归：两条确定性端到端用例，验证骨架可跑通。

1. business 路径 + create_ticket 写操作确认流（interrupt → resume → 落库）；
2. fallback_script 闲聊路径（零模型确定性出口）。

运行：pytest evals/l1
"""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph.build import build_graph
from app.graph.runtime import _graph_input


async def test_create_ticket_confirm_flow(wire):
    created = wire(task="create_ticket")
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "l1-ticket"}}

    # 第一轮：确定性工单分支推确认卡，此时不得真建单
    state = await graph.ainvoke(
        _graph_input("u1", "帮我建个工单,猫砂盆漏电", 1, 1, "", 0), config)
    interrupt_value = state["__interrupt__"][0].value
    assert interrupt_value["type"] == "confirm_ticket"
    assert interrupt_value["preview"] == {
        "ticket_type": "售后", "description": "猫砂盆漏电"}
    assert created == []

    # resume 确认后才落库，确定性节点返回完成话术
    state2 = await graph.ainvoke(
        Command(resume={"confirmed": True}), config)
    assert created == [(1, "猫砂盆漏电", "售后")]
    assert "已为您创建工单" in state2["answer"]


async def test_chitchat_uses_scripted_reply(wire):
    wire(task="chitchat")  # 零模型路径，无需注入假模型
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "l1-chitchat"}}

    state = await graph.ainvoke(
        _graph_input("u1", "你好呀", 1, 1, "", 0), config)

    assert "__interrupt__" not in state
    assert state["execution_route"] == "chitchat"
    assert state["answer"]  # 确定性兜底话术非空
