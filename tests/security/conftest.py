"""安全测试公共夹具：内存图 + 零外部依赖的端到端对抗环境。

与 tests/resilience/conftest.py 同构（编译 build_graph(None) 内存图、把写库副作用替换成
内存记录），单独定义是为了让 tests/security 自包含——CI 的安全门只跑这个目录，
不依赖 resilience 目录的夹具发现。
"""
import pytest
import os
from types import SimpleNamespace

from app.config import settings
from app.graph import nodes
from app.graph.build import build_graph
from app.graph.runtime import _graph_input


@pytest.fixture(autouse=True)
def _agentic_security_mode(monkeypatch):
    """D3:设 AGENTIC_SECURITY=1 时整目录在 Agentic RAG 开关开启下重跑,
    验证补检合并路径不削弱注入防护。默认不影响既有安全门。"""
    if os.environ.get("AGENTIC_SECURITY"):
        monkeypatch.setattr(settings, "agentic_rag_enabled", True)


@pytest.fixture
def graph():
    return build_graph(checkpointer=None)


@pytest.fixture
def isolated_db(monkeypatch):
    """整图运行可能触发的写库点全部替换为内存记录，保证测试不连真实 MySQL。"""
    records = {"messages": [], "low_conf": [], "audits": []}

    async def fake_append_message(*a, **k):
        records["messages"].append((a, k))

    async def fake_insert_low_conf(*a, **k):
        records["low_conf"].append((a, k))

    async def fake_insert_audit(*a, **k):
        records["audits"].append((a, k))

    monkeypatch.setattr(nodes.repository, "append_message", fake_append_message)
    monkeypatch.setattr(nodes.repository, "insert_low_confidence", fake_insert_low_conf)
    monkeypatch.setattr(nodes.engine.repository, "insert_tool_audit", fake_insert_audit)
    return records


def make_input(message: str = "猫窝能水洗吗", user_id: str = "u-1", cid: int = 100) -> dict:
    return _graph_input(user_id, message, cid, 1, "", 0)


def stub_task(monkeypatch, *, task: str, entities: dict | None = None,
              needs_clarification: bool = False) -> None:
    """让生产任务路由确定性返回指定 task，跳过真实 LLM。"""
    async def fake_classify(query: str, history: str = "", workflow_state: str = ""):
        slots = entities or {}
        return SimpleNamespace(
            execution_route="clarify" if needs_clarification else task,
            resolved_query=query, clarification="Please clarify" if needs_clarification else None,
            entities=slots, order_id=slots.get("order_id"), ticket_no=slots.get("ticket_no"),
            refund_id=slots.get("refund_id"),
            refund_product_mentions=slots.get("refund_product_mentions"),
            refund_issue_quote=slots.get("refund_issue_quote"),
            product_ids=slots.get("product_ids"),
            cart_quantity=slots.get("cart_quantity"),
        )

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)

def inject_chat_model(monkeypatch, model) -> None:
    """让 main_agent 用脚本化模型，不触网（节点以 get_chat_model 取模型）。"""
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: model)


def stub_query_understanding(monkeypatch) -> None:
    """查询理解不触网，返回标准形 + 空扩展。"""
    async def fake_understand(query_raw: str):
        return {"standard": query_raw, "expanded": []}

    monkeypatch.setattr(nodes.query_understanding, "understand", fake_understand)
