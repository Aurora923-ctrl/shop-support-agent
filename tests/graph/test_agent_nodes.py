import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph import nodes


def test_agent_messages_injects_evidence_on_knowledge():
    msgs = nodes._agent_messages(
        {"route": "knowledge", "evidence": "[1] 退货: 7天",
         "messages": [HumanMessage("能退吗")]})
    # 证据进的是用户侧消息,不进 system——system 要保持逐字不变才能命中前缀缓存
    assert isinstance(msgs[0], SystemMessage)
    assert "[1] 退货: 7天" not in msgs[0].content
    ctx = [m for m in msgs if isinstance(m, HumanMessage) and "[1] 退货: 7天" in m.content]
    assert len(ctx) == 1
    assert "query_faq" in ctx[0].content            # 指示别再检索,跟着证据一起搬过来了
    assert msgs[-2].content == "能退吗" and msgs[-1] is ctx[0]   # 紧跟用户那句之后


def test_agent_messages_no_evidence_on_business():
    msgs = nodes._agent_messages({"route": "business", "messages": [HumanMessage("订单1001")]})
    assert isinstance(msgs[0], SystemMessage)
    assert all("已检索到的知识证据" not in (m.content or "") for m in msgs)  # 整个列表都不该有


@pytest.mark.asyncio
async def test_route_request_writes_single_execution_route(monkeypatch):
    async def fake_classify(query, history, workflow_state=""):
        return nodes.route_classifier.RouteProposal(execution_route="refund_status_lookup")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    out = await nodes.route_request({
        "resolved_query": "订单1001退款到哪了",
        "messages": [HumanMessage("订单1001退款到哪了")],
    })
    assert out["execution_route"] == "refund_status_lookup"


@pytest.mark.asyncio
async def test_route_request_uses_task_result_as_single_decision(monkeypatch):
    async def fake_classify(query, history, workflow_state=""):
        return nodes.route_classifier.RouteProposal(execution_route="policy_search")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    out = await nodes.route_request({
        "resolved_query": "订单1001退款政策是什么，不是申请退款",
        "messages": [HumanMessage("订单1001退款政策是什么，不是申请退款")],
    })
    assert out["execution_route"] == "policy_search"


@pytest.mark.asyncio
async def test_context_task_can_resolve_followup_cart_request(monkeypatch):
    async def fake_classify(query, history, workflow_state=""):
        return nodes.route_classifier.RouteProposal(execution_route="add_to_cart")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    out = await nodes.route_request({
        "resolved_query": "定制项圈哪些不支持7天无理由退货",
        "messages": [HumanMessage("定制项圈哪些不支持7天无理由退货"),
                     HumanMessage("把上面推荐的商品都加入购物车")],
    })
    assert out["execution_route"] == "add_to_cart"


@pytest.mark.asyncio
async def test_context_task_selects_cart_route_for_explicit_add_request(monkeypatch):
    async def fake_classify(query, history, workflow_state=""):
        return nodes.route_classifier.RouteProposal(execution_route="add_to_cart")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    out = await nodes.route_request({
        "resolved_query": "定制项圈哪些不支持7天无理由退货",
        "presales_flow_status": "recommended",
        "presales_candidates": [{"product_id": "P2047"}],
        "messages": [HumanMessage("我想买定制项圈，哪些不支持7天无理由退货"),
                     HumanMessage("把上面推荐的商品都加入购物车")],
    })
    assert out["execution_route"] == "add_to_cart"


@pytest.mark.asyncio
async def test_route_classifier_refund_application_enters_refund_route(monkeypatch):
    async def fake_classify(query, history, workflow_state=""):
        return nodes.route_classifier.RouteProposal(execution_route="refund_application_prepare")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    out = await nodes.route_request({
        "resolved_query": "我想申请退款",
        "messages": [HumanMessage("我想申请退款")],
    })
    assert out["execution_route"] == "refund_application_prepare"


@pytest.fixture()
def builtin_only_specs(monkeypatch):
    """节点每轮现拉内置+MCP;单测锚定为仅内置,免网络依赖。"""
    from app.tools import registry

    async def only_builtin():
        return registry.builtin_specs()

    monkeypatch.setattr(nodes.registry, "get_all_specs", only_builtin)


@pytest.mark.asyncio
async def test_main_agent_accumulates_steps_and_tokens(monkeypatch, builtin_only_specs):
    ai = AIMessage("好的", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
    bound_names = []

    class FakeModel:
        def bind_tools(self, tools):
            bound_names.extend(tool.name for tool in tools)
            return self
        def bind(self, **kwargs):
            return self
        async def ainvoke(self, msgs, config=None):
            return ai

    monkeypatch.setattr(nodes, "get_chat_model", lambda **k: FakeModel())
    out = await nodes.main_agent({"messages": [HumanMessage("hi")], "steps": 1, "tokens_used": 100})
    assert out["steps"] == 2
    assert out["tokens_used"] == 115
    assert out["messages"][0] is ai
    assert "create_ticket" not in bound_names


@pytest.mark.asyncio
async def test_agent_tools_executes_normal_tool(monkeypatch, builtin_only_specs):
    from langchain_core.messages import ToolMessage

    from app.tools.engine import ToolRun

    async def fake_exec(tc, cid, specs, **kw):
        return ToolRun(tool_call_id=tc["id"], name=tc["name"], ok=True, status="成功",
                       tool_message=ToolMessage(content='{"status":"已发货"}',
                                                tool_call_id=tc["id"], name=tc["name"]))

    monkeypatch.setattr(nodes.engine, "execute_tool_call", fake_exec)
    ai = AIMessage("", tool_calls=[{"name": "query_logistics", "args": {"order_id": "1001"}, "id": "t1"}])
    out = await nodes.agent_tools({"messages": [ai], "conversation_id": 5})
    assert out["messages"][0].name == "query_logistics"
    assert not out.get("suggested_actions")


@pytest.mark.asyncio
async def test_agent_tools_rejects_legacy_create_ticket_call(monkeypatch, builtin_only_specs):
    """旧 checkpoint 残留的模型建单调用只能被权限门拒绝，不能恢复第二条写路径。"""
    from langchain_core.messages import ToolMessage

    from app.tools.engine import ToolRun

    seen = {}

    async def fake_exec(tc, cid, specs, **kw):
        seen["confirmed"] = kw.get("confirmed", False)
        seen["deny_note"] = kw.get("deny_note")
        return ToolRun(tool_call_id=tc["id"], name=tc["name"], ok=False, status="权限拒绝",
                       tool_message=ToolMessage(content="create_ticket 未执行",
                                                tool_call_id=tc["id"], name=tc["name"], status="error"))

    monkeypatch.setattr(nodes.engine, "execute_tool_call", fake_exec)
    ai = AIMessage("", tool_calls=[{"name": "create_ticket",
                    "args": {"description": "猫砂盆漏电", "ticket_type": "售后"},
                    "id": "t9"}])
    out = await nodes.agent_tools({"messages": [ai], "conversation_id": 5})
    assert not out.get("suggested_actions")
    assert seen["confirmed"] is False
    assert "确定性确认流程" in seen["deny_note"]
    assert out["messages"][0].status == "error"


@pytest.mark.asyncio
async def test_agent_tools_rejects_legacy_submit_refund(monkeypatch, builtin_only_specs):
    async def fake_exec(tc, cid, specs, **kw):
        raise AssertionError("旧 submit_refund 不应进入工具执行引擎")

    monkeypatch.setattr(nodes.engine, "execute_tool_call", fake_exec)
    uid = "u-agent"
    mine = "1001"

    async def fake_owns(uid, oid):
        return True

    ai = AIMessage("", tool_calls=[{"name": "submit_refund",
                    "args": {"order_id": mine}, "id": "t8"}])
    out = await nodes.agent_tools({
        "messages": [ai], "conversation_id": 5, "user_id": uid,
        "route": "refund_flow", "order_data": {"order_id": mine},
        "evidence": "[1] 退款政策",
    })
    assert not out.get("suggested_actions")
    assert out["messages"][0].status == "error"
    assert out["messages"][0].tool_call_id == "t8"


async def test_legacy_submit_refund_is_always_rejected(monkeypatch, builtin_only_specs):
    async def fake_exec(tc, cid, specs, **kw):
        raise AssertionError("submit_refund 不应进引擎")

    monkeypatch.setattr(nodes.engine, "execute_tool_call", fake_exec)
    uid, his = "u-agent", "4001"
    ai = AIMessage("", tool_calls=[{"name": "submit_refund",
                    "args": {"order_id": his}, "id": "t9"}])
    out = await nodes.agent_tools({
        "messages": [ai], "conversation_id": 5, "user_id": uid,
        "route": "refund_flow", "order_data": {"order_id": his},
        "evidence": "[1] 退款政策",
    })
    assert not out.get("suggested_actions")
    assert out["messages"][0].status == "error"


@pytest.mark.asyncio
async def test_warranty_rejects_foreign_order_before_mcp_call(
        monkeypatch, builtin_only_specs):
    async def fake_exec(tc, cid, specs, **kw):
        raise AssertionError("他人订单保修查询不应发送给 MCP Server")

    async def fake_owns(user_id, order_id):
        return False

    async def fake_list_orders(user_id):
        return [{"order_id": "OWN-1001"}]

    monkeypatch.setattr(nodes.engine, "execute_tool_call", fake_exec)
    monkeypatch.setattr(nodes.business, "owns_order", fake_owns)
    monkeypatch.setattr(nodes.business, "list_user_orders", fake_list_orders)
    ai = AIMessage("", tool_calls=[{
        "name": "query_warranty",
        "args": {"order_id": "FOREIGN-ORDER"},
        "id": "warranty-1",
    }])

    out = await nodes.agent_tools({
        "messages": [ai], "conversation_id": 5, "user_id": "u-agent",
    })

    assert out["messages"][0].status == "error"
    assert out["suggested_actions"][0]["type"] == "select_order"
