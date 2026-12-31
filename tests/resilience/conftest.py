"""故障注入测试公共夹具。

设计原则:
- 编译无 checkpointer 的内存图(build_graph(None)),零外部中间件、可在 CI 反复跑;
- 把整图运行中所有写库副作用替换成内存记录,保证测试不连真实 MySQL;
- 故障在「真实组件/连接层」注入(如 milvus_client.acall 抛连接异常),而非在节点里
  直接塞降级结果,以此证明容错代码在真实故障下确实被触发。
"""
import pytest
from types import SimpleNamespace

from app.graph import nodes
from app.graph.build import build_graph
from app.graph.runtime import _graph_input


@pytest.fixture
def graph():
    return build_graph(checkpointer=None)


@pytest.fixture
def isolated_db(monkeypatch):
    """整图运行可能触发的写库点全部替换为内存记录,保证零外部依赖。"""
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
    """让 main_agent 用脚本化模型,不触网(节点以 get_chat_model 取模型)。"""
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: model)


def use_builtin_specs_only(monkeypatch) -> None:
    """工具清单只保留内置工具,不拉 MCP 清单(执行故障仍由内置工具替身触发)。"""
    from app.tools import registry

    async def only_builtin():
        return registry.builtin_specs()

    monkeypatch.setattr(nodes.registry, "get_all_specs", only_builtin)


def stub_query_understanding(monkeypatch) -> None:
    """查询理解不触网,返回标准形 + 空扩展。"""
    async def fake_understand(query_raw: str):
        return {"standard": query_raw, "expanded": []}

    monkeypatch.setattr(nodes.query_understanding, "understand", fake_understand)


def stub_embeddings(monkeypatch, dim: int = 8) -> None:
    """嵌入不触网:retrieval 在 Milvus 调用前先 embed_query,用假向量替换,
    同时避免 embeddings 进程内单例 client 跨测试被关闭的问题。"""
    from app.core import embeddings

    async def fake_embed_query(query: str):
        return [0.01] * dim

    monkeypatch.setattr(embeddings, "embed_query", fake_embed_query)
