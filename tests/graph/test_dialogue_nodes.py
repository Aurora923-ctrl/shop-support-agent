import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.graph import nodes


@pytest.mark.asyncio
async def test_route_request_writes_task_and_route(monkeypatch):
    async def fake_classify(query, history="", workflow_state=""):
        return nodes.route_classifier.RouteProposal(execution_route="policy_search")
    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    out = await nodes.route_request({"messages": [HumanMessage("这个能退吗")],
                                       "resolved_query": "蓝牙耳机还能申请退货吗"})
    assert out["execution_route"] == "policy_search"
    assert out["trace"]["route"] == "policy_search"
    assert out["trace"]["route_model_call_count"] == 1


@pytest.mark.asyncio
async def test_route_request_preserves_refund_candidates_as_entities(monkeypatch):
    candidates = {
        "order_id": "OWN-1001",
        "refund_product_mentions": ["猫砂盆"],
        "refund_issue_quote": "通电后漏电",
    }

    async def fake_classify(query, history="", workflow_state=""):
        return nodes.route_classifier.RouteProposal(
            execution_route="refund_application_prepare", entities={"order_id": "OWN-1001"},
            order_id="OWN-1001", refund_product_mentions=["猫砂盆"],
            refund_issue_quote="通电后漏电",
        )

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    raw = "订单号 OWN-1001 的猫砂盆通电后漏电，帮我申请退款"
    out = await nodes.route_request({"resolved_query": raw, "messages": [HumanMessage(raw)]})
    assert out["entities"] == candidates
    assert out["execution_route"] == "refund_application_prepare"


def test_get_chat_model_honors_model_override():
    from app.core.llm import get_chat_model
    m = get_chat_model(model="glm-4-flash")
    assert m.model_name == "glm-4-flash"
    d = get_chat_model()
    from app.config import settings
    assert d.model_name == settings.chat_model


@pytest.mark.asyncio
async def test_route_classifier_uses_recent_history_for_reference_resolution(monkeypatch):
    seen = {}

    async def fake_classify(query, history="", workflow_state=""):
        seen.update(query=query, history=history, workflow=workflow_state)
        return nodes.route_classifier.RouteProposal(
            execution_route="policy_search", resolved_query="蓝牙耳机还能申请退货吗")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    out = await nodes.route_request({"messages": [
        HumanMessage("蓝牙耳机什么时候到"), AIMessage("预计明天"), HumanMessage("这个能退吗")]})
    assert "这个能退吗" == seen["query"]
    assert "蓝牙耳机什么时候到" in seen["history"]
    assert out["resolved_query"] == "蓝牙耳机还能申请退货吗"


# ---- 订单号解析与订单列表 ----

def test_extract_order_id():
    assert nodes._extract_order_id("订单1001的物流") == "1001"
    assert nodes._extract_order_id("尾号 20260701 那单") == "20260701"
    assert nodes._extract_order_id("我要退货") is None


async def test_list_user_orders_stable(db_session_factory):
    # 显式用测试库 fixture:否则无参测试会连到开发库。干净测试库无电商种子数据,
    # 白名单演示单快照查不到(None 保护跳过),稳定返回空列表
    from app.tools import business
    a = await business.list_user_orders("u-42")
    b = await business.list_user_orders("u-42")
    assert a == b == []


# ---- 历史 submit_refund fail-closed 兼容 ----

@pytest.mark.asyncio
async def test_agent_tools_rejects_legacy_submit_refund(monkeypatch):
    uid = "u1"
    mine = "1001"
    ai = AIMessage(content="", tool_calls=[
        {"id": "r1", "name": "submit_refund", "args": {"order_id": mine, "reason": None}}])
    out = await nodes.agent_tools({
        "messages": [ai], "user_id": uid, "conversation_id": 7,
        "route": "refund_flow", "order_data": {"order_id": mine},
        "evidence": "退款政策",
    })
    assert not out.get("suggested_actions")
    tm = out["messages"][0]
    assert tm.name == "submit_refund"
    assert tm.status == "error"
    assert "退款" in tm.content


def test_agent_messages_knowledge_path_still_injects_evidence():
    msgs = nodes._agent_messages({
        "route": "knowledge", "evidence": "[1] 运费: 满99包邮",
        "messages": [HumanMessage("运费多少")]})
    assert "满99包邮" not in msgs[0].content                  # 不进 system
    assert "满99包邮" in msgs[-1].content                     # 放宽条件后知识路不回归


# ---- Task 10: script_reply 按意图分文案 ----

@pytest.mark.asyncio
async def test_script_reply_by_task():
    from app.core.prompts import SCRIPT_REPLY_CHITCHAT, SCRIPT_REPLY_OTHER
    chit = await nodes.script_reply({"execution_route": "chitchat"})
    assert chit["answer"] == SCRIPT_REPLY_CHITCHAT
    assert chit["trace"]["route"] == "fallback_script"
    other = await nodes.script_reply({"execution_route": "clarify"})
    assert other["answer"] == SCRIPT_REPLY_OTHER
