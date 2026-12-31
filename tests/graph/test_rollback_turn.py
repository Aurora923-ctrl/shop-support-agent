"""失败轮次测试:无可见输出时回滚;已有流式输出时保留并标记为未完成。"""
import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from app.graph import runtime


@pytest.fixture()
def _quiet_tail(monkeypatch):
    """屏蔽轮末两个副作用(settle_layers 会读 state/写库,摘要会起后台任务)。"""
    async def noop(*a, **k):
        return None

    monkeypatch.setattr(runtime, "settle_layers", noop)
    monkeypatch.setattr(runtime.summarizer, "maybe_schedule_summary", noop)


def _conv_anchor(monkeypatch, cid=7):
    """让 _ensure_conversation 拿到一个属于 u1 的会话锚点。"""
    async def fake_get(cid):
        return SimpleNamespace(
            user_id="u1", summary=None,
            summary_upto_msg_id=0, layer1_from_msg_id=0)

    monkeypatch.setattr(runtime.repository, "get_conversation", fake_get)


def _async_return(value):
    async def _f(*a, **k):
        return value

    return _f


def _async_record(bucket):
    async def _f(cid, mid):
        bucket.append((cid, mid))

    return _f


# ---- 单元层:回滚动作与异常透传 ----

@pytest.mark.asyncio
async def test_run_turn_rolls_back_and_reraises(monkeypatch, _quiet_tail):
    deleted = []

    class FakeGraph:
        def __init__(self):
            self.removes = None

        async def ainvoke(self, inp, config):
            raise RuntimeError("模型网关超时")

        async def aget_state(self, config):
            # 图已跑过一个 super-step:checkpoint 残留入口消息 + 半截 AI 消息
            # (真实 checkpoint 里模型输出的消息都带 id)
            return SimpleNamespace(values={"messages": [
                HumanMessage("订单什么时候发货", id="db-1"),
                AIMessage("您的订单", id="ai-1"),
            ]})

        async def aupdate_state(self, config, values):
            self.removes = values["messages"]

    graph = FakeGraph()
    _conv_anchor(monkeypatch)
    monkeypatch.setattr(runtime.repository, "append_message",
                        _async_return(1))
    monkeypatch.setattr(runtime.repository, "delete_message",
                        _async_record(deleted))
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)

    with pytest.raises(RuntimeError, match="模型网关超时"):
        await runtime.run_turn("u1", "订单什么时候发货", 7)

    # MySQL 侧:本轮 user 行被删
    assert deleted == [(7, 1)]
    # checkpointer 侧:从锚点起两条消息都下发 RemoveMessage,原异常类型不变
    assert isinstance(graph.removes[0], RemoveMessage)
    assert len(graph.removes) == 2
    assert [r.id for r in graph.removes] == ["db-1", "ai-1"]


@pytest.mark.asyncio
async def test_rollback_keeps_user_message_when_checkpoint_read_fails(monkeypatch):
    deleted = []

    class BrokenCheckpoint:
        async def aget_state(self, config):
            raise RuntimeError("checkpoint unavailable")

    monkeypatch.setattr(runtime, "get_graph", lambda: BrokenCheckpoint())
    monkeypatch.setattr(runtime.repository, "delete_message", _async_record(deleted))

    await runtime._rollback_turn(7, 12, {"configurable": {"thread_id": "7"}})

    assert deleted == []


@pytest.mark.asyncio
@pytest.mark.parametrize("values", [
    {"ticket_flow_status": "executing"},
    {"ticket_created": True},
    {"presales_flow_status": "executing"},
    {"trace": {"ticket_execute": {"status": "error"}}},
])
async def test_rollback_keeps_user_message_when_write_may_have_started(
        monkeypatch, values):
    deleted = []
    updates = []

    class WriteStartedCheckpoint:
        async def aget_state(self, config):
            return SimpleNamespace(values={"messages": [
                HumanMessage("请处理", id="db-12"),
                AIMessage("写入中", id="ai-12"),
            ], **values})

        async def aupdate_state(self, config, patch):
            updates.append(patch)

    monkeypatch.setattr(runtime, "get_graph", lambda: WriteStartedCheckpoint())
    monkeypatch.setattr(runtime.repository, "delete_message", _async_record(deleted))

    await runtime._rollback_turn(7, 12, {"configurable": {"thread_id": "7"}})

    assert deleted == []
    assert updates == []


@pytest.mark.asyncio
async def test_run_turn_circuit_open_does_not_rollback(monkeypatch, _quiet_tail):
    from app.gateway.circuit import CircuitOpenError

    deleted = []

    class FakeGraph:
        async def ainvoke(self, inp, config):
            raise CircuitOpenError("chat", "https://upstream.test", 10)

        async def aupdate_state(self, config, values):
            return None

    _conv_anchor(monkeypatch)
    monkeypatch.setattr(runtime.repository, "append_message",
                        _async_return(1))
    monkeypatch.setattr(runtime.repository, "delete_message",
                        _async_record(deleted))
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())

    out = await runtime.run_turn("u1", "你好", 7)

    # 熔断是成功的降级轮:消息全保留,不触发回滚
    assert deleted == []
    assert out["state"]["trace"]["degraded"] is True


@pytest.mark.asyncio
async def test_stream_turn_rolls_back_non_circuit_error(monkeypatch, _quiet_tail):
    deleted = []

    class FakeGraph:
        async def astream(self, inp, config, stream_mode=None):
            raise RuntimeError("节点崩溃")
            yield

        async def aget_state(self, config):
            return SimpleNamespace(values={"messages": []})

    _conv_anchor(monkeypatch)
    monkeypatch.setattr(runtime.repository, "append_message",
                        _async_return(1))
    monkeypatch.setattr(runtime.repository, "delete_message",
                        _async_record(deleted))
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())

    with pytest.raises(RuntimeError):
        async for _ in runtime.stream_turn("u1", "你好", 7):
            pass

    assert deleted == [(7, 1)]


@pytest.mark.asyncio
async def test_stream_turn_persists_partial_answer_and_repairs_checkpoint(
        monkeypatch, _quiet_tail):
    saved = []
    updates = []

    class FakeGraph:
        async def astream(self, inp, config, stream_mode=None):
            yield ("messages", (AIMessage("已确认"), {"langgraph_node": "main_agent"}))
            yield ("messages", (AIMessage("部分信息"), {"langgraph_node": "main_agent"}))
            raise RuntimeError("节点崩溃")

        async def aget_state(self, config):
            return SimpleNamespace(values={"messages": [
                HumanMessage("问题", id="db-1"),
                AIMessage("checkpoint残留", id="ai-1"),
            ]})

        async def aupdate_state(self, config, values):
            updates.extend(values["messages"])

    async def fake_append(cid, role, content=None, **kwargs):
        saved.append((cid, role, content, kwargs))
        return 1

    _conv_anchor(monkeypatch)
    monkeypatch.setattr(runtime.repository, "append_message", fake_append)
    monkeypatch.setattr(runtime.repository, "delete_message",
                        _async_record([]))
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())

    events = [event async for event in runtime.stream_turn("u1", "问题", 7)]

    assert [event["type"] for event in events] == [
        "delta", "delta", "partial_error"]
    assert "".join(event["text"] for event in events if event["type"] == "delta") == (
        "已确认部分信息")
    assert saved[-1] == (
        7, "assistant", "已确认部分信息", {"is_partial": True})
    assert isinstance(updates[0], RemoveMessage)
    assert updates[0].id == "ai-1"
    assert isinstance(updates[1], AIMessage)
    assert updates[1].id == "partial-1"
    assert "内容不完整" in updates[1].content


@pytest.mark.asyncio
async def test_stream_turn_cancellation_before_output_rolls_back(
        monkeypatch, _quiet_tail):
    deleted = []

    class FakeGraph:
        async def astream(self, inp, config, stream_mode=None):
            raise asyncio.CancelledError()
            yield

        async def aget_state(self, config):
            return SimpleNamespace(values={"messages": []})

    _conv_anchor(monkeypatch)
    monkeypatch.setattr(runtime.repository, "append_message", _async_return(1))
    monkeypatch.setattr(runtime.repository, "delete_message",
                        _async_record(deleted))
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())

    with pytest.raises(asyncio.CancelledError):
        async for _ in runtime.stream_turn("u1", "你好", 7):
            pass

    assert deleted == [(7, 1)]


@pytest.mark.asyncio
async def test_closing_stream_after_delta_persists_partial_answer(
        monkeypatch, _quiet_tail):
    saved = []
    updates = []

    class FakeGraph:
        async def astream(self, inp, config, stream_mode=None):
            yield ("messages", (AIMessage("已经发出"), {"langgraph_node": "main_agent"}))
            await asyncio.Event().wait()

        async def aget_state(self, config):
            return SimpleNamespace(values={"messages": [
                HumanMessage("问题", id="db-1"),
                AIMessage("checkpoint残留", id="ai-1"),
            ]})

        async def aupdate_state(self, config, values):
            updates.extend(values["messages"])

    async def fake_append(cid, role, content=None, **kwargs):
        saved.append((cid, role, content, kwargs))
        return 1

    _conv_anchor(monkeypatch)
    monkeypatch.setattr(runtime.repository, "append_message", fake_append)
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())

    stream = runtime.stream_turn("u1", "问题", 7)
    first = await anext(stream)
    assert first == {"type": "delta", "text": "已经发出"}

    await stream.aclose()

    assert saved == [
        (7, "user", "问题", {}),
        (7, "assistant", "已经发出", {"is_partial": True}),
    ]
    assert isinstance(updates[-1], AIMessage)
    assert updates[-1].id == "partial-1"
    assert "内容不完整" in updates[-1].content


# ---- 集成层:InMemorySaver + 真实 MySQL 测试库,重试无重复 ----

@pytest.mark.asyncio
async def test_failed_then_retry_leaves_no_duplicate(
        monkeypatch, db_session_factory, _quiet_tail):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    from app.graph.state import ConversationState

    cid = await runtime.repository.create_conversation("u1")

    async def first_node(state):
        # 先完成一个 super-step,制造 checkpoint 残留
        return {"messages": [AIMessage("半截答复")]}

    async def boom_node(state):
        raise RuntimeError("模型网关超时")

    fail_builder = StateGraph(ConversationState)
    fail_builder.add_node("first", first_node)
    fail_builder.add_node("boom", boom_node)
    fail_builder.add_edge(START, "first")
    fail_builder.add_edge("first", "boom")
    fail_builder.add_edge("boom", END)
    saver = InMemorySaver()
    fail_graph = fail_builder.compile(checkpointer=saver)
    monkeypatch.setattr(runtime, "get_graph", lambda: fail_graph)

    with pytest.raises(RuntimeError):
        await runtime.run_turn("u1", "订单什么时候发货", cid)

    # MySQL:无残留消息;checkpointer:锚点消息已移除
    assert await runtime.repository.list_messages(cid) == []
    cfg = {"configurable": {"thread_id": str(cid)}}
    st = await fail_graph.aget_state(cfg)
    assert not any(getattr(m, "id", "") == "db-1" for m in st.values.get("messages", []))

    # 客户重试:成功图(含 log 风格节点落 assistant 行)
    async def good_node(state):
        return {"answer": "预计明天送达", "messages": [AIMessage("预计明天送达")]}

    async def log_node(state):
        await runtime.repository.append_message(
            state["conversation_id"], "assistant", content="预计明天送达")
        return {}

    ok_builder = StateGraph(ConversationState)
    ok_builder.add_node("good", good_node)
    ok_builder.add_node("log", log_node)
    ok_builder.add_edge(START, "good")
    ok_builder.add_edge("good", "log")
    ok_builder.add_edge("log", END)
    ok_graph = ok_builder.compile(checkpointer=InMemorySaver())
    monkeypatch.setattr(runtime, "get_graph", lambda: ok_graph)

    await runtime.run_turn("u1", "订单什么时候发货", cid)

    dialog = await runtime.repository.list_dialog_messages(cid)
    roles = [(m.role, m.content) for m in dialog]
    assert roles == [
        ("user", "订单什么时候发货"),
        ("assistant", "预计明天送达"),
    ]
