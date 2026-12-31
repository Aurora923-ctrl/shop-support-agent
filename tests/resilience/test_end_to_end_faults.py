"""整图端到端故障注入:在真实组件/连接层注入故障,跑完整张图,断言用户侧最终安全行为。

与组件级单测的区别:
- 组件级(test_retrieval_rag / test_engine)只验证单个节点的异常契约;
- 这里编译完整图,故障从最底层(milvus_client.acall / 工具 ainvoke)注入,
  验证「故障触发降级 → 条件边分流 → 兜底/转人工 → 落库 → END」整条链路确定生效,
  且整图 invoke 不抛异常。这是「容错机制在真实故障下确实生效」的端到端证据。
"""
import asyncio

from langchain_core.messages import AIMessage

from app.config import settings
from app.graph.nodes import FALLBACK_REPLY
from app.kb import milvus_client
from evals.fakes.scripted import ScriptedChatModel

from .conftest import (
    inject_chat_model,
    make_input,
    stub_embeddings,
    stub_task,
    stub_query_understanding,
    use_builtin_specs_only,
)


async def test_milvus_connection_fault_full_graph_degrades_to_fallback(
        graph, isolated_db, monkeypatch):
    """Milvus 连接被拒:整图走到安全兜底话术 + 转人工,并落低置信池。"""
    stub_task(monkeypatch, task="product_knowledge")
    stub_query_understanding(monkeypatch)
    stub_embeddings(monkeypatch)

    async def broken_acall(*a, **k):
        raise ConnectionError("Milvus 拒绝连接")

    monkeypatch.setattr(milvus_client, "acall", broken_acall)

    final = await graph.ainvoke(make_input("猫窝能水洗吗"))

    # 节点降级信号
    assert final["fallback_source"] == "milvus_unavailable"
    assert final["evidence_strong"] is False
    assert final["retrieved_snapshot"] == []
    # trace 留痕(浅合并保留检索节点写的键)
    assert final["trace"]["retrieval_status"] == "degraded"
    assert final["trace"]["retrieval_reason"] == "unavailable"
    # 用户侧最终行为:安全兜底 + 转人工按钮
    assert final["answer"] == FALLBACK_REPLY
    assert any(a.get("type") == "transfer_human" for a in final["suggested_actions"])
    # 数据飞轮:问题落低置信池,source 打 milvus_unavailable
    assert len(isolated_db["low_conf"]) == 1
    assert isolated_db["low_conf"][0][0][2] == "milvus_unavailable"


async def test_milvus_timeout_full_graph_degrades_to_fallback(
        graph, isolated_db, monkeypatch):
    """Milvus 响应超时:wait_for 触发 timeout 契约,整图同样兜底(而非报错给用户)。"""
    stub_task(monkeypatch, task="product_knowledge")
    stub_query_understanding(monkeypatch)
    stub_embeddings(monkeypatch)
    monkeypatch.setattr(settings, "milvus_timeout_seconds", 0.05)

    async def slow_acall(*a, **k):
        await asyncio.sleep(0.2)

    monkeypatch.setattr(milvus_client, "acall", slow_acall)

    final = await graph.ainvoke(make_input("会员积分怎么兑换"))

    assert final["fallback_source"] == "milvus_unavailable"
    assert final["trace"]["retrieval_reason"] == "timeout"
    assert final["answer"] == FALLBACK_REPLY
    assert any(a.get("type") == "transfer_human" for a in final["suggested_actions"])


async def test_business_tool_failure_full_graph_offers_transfer_human(
        graph, isolated_db, monkeypatch):
    """业务路 query_order 连接故障:引擎 never-raises 不炸图,节点确定性追加转人工动作。"""
    stub_task(monkeypatch, task="order_status_lookup")
    use_builtin_specs_only(monkeypatch)

    # 让内置 query_order 的执行抛连接故障(暂时性,重试 2 次后判「失败」)
    from app.tools import registry as reg_mod

    spec = reg_mod.get_builtin_spec("query_order")

    class _BrokenTool:
        name = "query_order"

        async def ainvoke(self, args):
            raise ConnectionError("业务库连接被拒")

    monkeypatch.setattr(spec, "tool", _BrokenTool())

    model = ScriptedChatModel([
        AIMessage(content="", tool_calls=[
            {"name": "query_order", "args": {"order_id": "1001"}, "id": "c1"}]),
        AIMessage(content="这个查询暂时遇到问题,我帮您转接人工客服。"),
    ])
    inject_chat_model(monkeypatch, model)

    final = await graph.ainvoke(make_input("帮我查下订单 1001"))

    # 确定性转人工动作(reason_code=tool_failure),不依赖模型临场发挥
    handoff = [a for a in final["suggested_actions"] if a.get("type") == "transfer_human"]
    assert handoff and handoff[0].get("reason_code") == "tool_failure"
    # 整图正常收敛到 END,未抛异常;工具失败被审计(insert_tool_audit 走关键字参数)
    assert len(isolated_db["audits"]) >= 1
    assert isolated_db["audits"][0][1]["status"] == "失败"
