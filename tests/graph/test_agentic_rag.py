"""Agentic RAG 有界补检循环测试（P0-1）。

1.1 地基阶段:缺口查询校验纯函数 + plan_gap_queries fail-safe(不改图,零线上影响)。
1.2 接线阶段会在此追加路由判定表/合并/轮次封顶/resume/关闭一致性用例。
"""
import pytest
import time

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.core import query_gap
from app.core.query_gap import _GapPlan, validate_gap_queries
from app.core import retrieval
from app.config import settings
from app.graph import nodes, routing, runtime
from app.graph.build import build_graph
from app.graph.runtime import _graph_input
from evals.fakes.scripted import ScriptedChatModel
from app.gateway.circuit import CircuitOpenError
from tests.security.conftest import (
    stub_task, stub_query_understanding,
)


# ---------------- 1.1 缺口查询确定性校验 ----------------

def test_validate_rejects_empty_and_whitespace():
    assert validate_gap_queries(["", "   ", "\t"], [], 2) == []


def test_validate_rejects_overlong():
    long_q = "猫" * 61
    assert validate_gap_queries([long_q], [], 2) == []
    assert validate_gap_queries(["猫" * 60], [], 2) == ["猫" * 60]


def test_validate_rejects_control_and_zero_width():
    assert validate_gap_queries(["保修\x00政策"], [], 2) == []
    assert validate_gap_queries(["保修\u200b政策"], [], 2) == []
    assert validate_gap_queries(["保修\n政策"], [], 2) == []


def test_validate_dedup_against_used_queries():
    # 归一化去空白+casefold 后与历史重复即剔除
    used = ["保修期内非人为损坏怎么处理"]
    assert validate_gap_queries(["保修期内非人为损坏怎么处理", "寄修运费谁承担"], used, 2) == ["寄修运费谁承担"]
    assert validate_gap_queries(["保修期内非人为损坏 怎么处理"], used, 2) == []


def test_validate_truncates_to_max():
    qs = ["查询一", "查询二", "查询三"]
    assert validate_gap_queries(qs, [], 2) == ["查询一", "查询二"]


def test_validate_all_duplicate_returns_empty():
    assert validate_gap_queries(["同一查询", "同一查询"], ["同一查询"], 2) == []


def test_validate_dedup_within_batch():
    assert validate_gap_queries(["重复查询", "重复查询", "另一查询"], [], 2) == ["重复查询", "另一查询"]


# ---------------- 1.1 plan_gap_queries fail-safe ----------------

def _inputs(**over):
    base = dict(user_raw="保修期内坏了怎么办", seed_query="保修期内非人为损坏处理流程",
                evidence_snapshot=[{"question": "保修政策", "answer": "整机保修12个月"}],
                selfcheck_reason="缺少寄修流程", signals={"top1_score": 0.2},
                used_queries=["保修期内非人为损坏处理流程"], round_no=1, max_queries=2)
    base.update(over)
    return base


async def test_plan_model_stop_returns_stop(monkeypatch):
    async def fake(_inputs):
        return _GapPlan(action="stop", focus="证据已够", queries=[])
    monkeypatch.setattr(query_gap, "_call_model", fake)
    out = await query_gap.plan_gap_queries(**_inputs())
    assert out["action"] == "stop" and out["queries"] == []
    assert out["stop_reason"] == "model_stop"


async def test_plan_requery_filters_and_truncates(monkeypatch):
    async def fake(_inputs):
        return _GapPlan(action="requery", focus="缺寄修与运费",
                        queries=["寄修流程", "保修期内非人为损坏处理流程", "寄修运费承担", "第三条"])
    monkeypatch.setattr(query_gap, "_call_model", fake)
    out = await query_gap.plan_gap_queries(**_inputs())
    assert out["action"] == "requery"
    # 与历史重复的剔除,截断至 2 条
    assert out["queries"] == ["寄修流程", "寄修运费承担"]


async def test_plan_all_duplicate_stops(monkeypatch):
    async def fake(_inputs):
        return _GapPlan(action="requery", focus="x", queries=["保修期内非人为损坏处理流程"])
    monkeypatch.setattr(query_gap, "_call_model", fake)
    out = await query_gap.plan_gap_queries(**_inputs())
    assert out["action"] == "stop" and out["stop_reason"] == "all_duplicate_or_invalid"


async def test_plan_model_error_failsafe_stop(monkeypatch):
    async def fake(_inputs):
        raise RuntimeError("上游 500")
    monkeypatch.setattr(query_gap, "_call_model", fake)
    out = await query_gap.plan_gap_queries(**_inputs())
    assert out["action"] == "stop" and out["stop_reason"] == "gap_model_error"


async def test_plan_circuit_open_propagates(monkeypatch):
    async def fake(_inputs):
        raise CircuitOpenError("chat", "test-origin", 0.0)
    monkeypatch.setattr(query_gap, "_call_model", fake)
    with pytest.raises(CircuitOpenError):
        await query_gap.plan_gap_queries(**_inputs())


# ---------------- 1.2 route_evidence_gate 判定表(D1 逐行) ----------------

def _enable(monkeypatch, **over):
    monkeypatch.setattr(settings, "agentic_rag_enabled", True)
    monkeypatch.setattr(settings, "agentic_rag_max_rounds", 2)
    monkeypatch.setattr(settings, "agentic_rag_round_cost_seconds", 4.0)
    for k, v in over.items():
        monkeypatch.setattr(settings, k, v)


def _weak_state(**over):
    base = {"evidence_strong": False, "fallback_source": "retrieval_low_conf",
            "agentic_round": 0, "agentic_stop_reason": "",
            "agentic_deadline": time.monotonic() + 100, "trace": {}}
    base.update(over)
    return base


def test_gate_strong_always_main(monkeypatch):
    _enable(monkeypatch)
    assert routing.route_evidence_gate({"evidence_strong": True}) == "strong"
    monkeypatch.setattr(settings, "agentic_rag_enabled", False)
    assert routing.route_evidence_gate({"evidence_strong": True}) == "strong"


def test_gate_disabled_returns_strong_or_weak(monkeypatch):
    monkeypatch.setattr(settings, "agentic_rag_enabled", False)
    assert routing.route_evidence_gate({"evidence_strong": True}) == "strong"
    assert routing.route_evidence_gate({"evidence_strong": False}) == "weak"


def test_gate_milvus_unavailable_no_retry(monkeypatch):
    _enable(monkeypatch)
    assert routing.route_evidence_gate(_weak_state(fallback_source="milvus_unavailable")) == "weak"


def test_gate_selfcheck_fault_no_retry(monkeypatch):
    _enable(monkeypatch)
    assert routing.route_evidence_gate(_weak_state(trace={"self_check": "证据自评失败"})) == "weak"


def test_gate_gap_stop_no_retry(monkeypatch):
    _enable(monkeypatch)
    assert routing.route_evidence_gate(_weak_state(agentic_stop_reason="model_stop")) == "weak"


def test_gate_round_cap(monkeypatch):
    _enable(monkeypatch)
    assert routing.route_evidence_gate(_weak_state(agentic_round=2)) == "weak"
    assert routing.route_evidence_gate(_weak_state(agentic_round=1)) == "retry"


def test_gate_time_budget(monkeypatch):
    _enable(monkeypatch)
    assert routing.route_evidence_gate(_weak_state(agentic_deadline=time.monotonic() - 1)) == "weak"


def test_gate_retry_when_eligible(monkeypatch):
    _enable(monkeypatch)
    assert routing.route_evidence_gate(_weak_state()) == "retry"


# ---------------- 1.2 合并规则(D1) ----------------

def test_merge_hits_dedup_keep_max_sort_truncate(monkeypatch):
    monkeypatch.setattr(settings, "rerank_top_k", 2)
    a = [{"id": 1, "rerank_score": 0.5}, {"id": 2, "rerank_score": 0.9}]
    b = [{"id": 1, "rerank_score": 0.8}, {"id": 3, "rerank_score": 0.7}]
    out = nodes._merge_hits(a, b)
    assert [h["id"] for h in out] == [2, 1]  # 降序+截断 top2;id1 取最高 0.8
    assert out[1]["rerank_score"] == 0.8


# ---------------- 1.2 gap_rewrite 节点状态推进 ----------------

async def test_gap_rewrite_requery_advances_round(monkeypatch):
    async def fake_plan(**kw):
        return {"action": "requery", "focus": "缺寄修", "queries": ["寄修流程"], "stop_reason": ""}
    monkeypatch.setattr(nodes.query_gap, "plan_gap_queries", fake_plan)
    state = {"messages": [], "agentic_round": 0, "agentic_queries": [],
             "retrieved_snapshot": [], "trace": {"agentic_rag": {"seed_query": "保修流程"}}}
    out = await nodes.gap_rewrite(state)
    assert out["agentic_round"] == 1
    assert out["agentic_pending_queries"] == ["寄修流程"]
    assert out["agentic_queries"] == ["寄修流程"]
    assert out["agentic_stop_reason"] == ""


async def test_gap_rewrite_stop_keeps_round(monkeypatch):
    async def fake_plan(**kw):
        return {"action": "stop", "focus": "", "queries": [], "stop_reason": "model_stop"}
    monkeypatch.setattr(nodes.query_gap, "plan_gap_queries", fake_plan)
    state = {"messages": [], "agentic_round": 1, "agentic_queries": ["旧查询"],
             "retrieved_snapshot": [], "trace": {"agentic_rag": {"seed_query": "x"}}}
    out = await nodes.gap_rewrite(state)
    assert out["agentic_round"] == 1  # stop 不推进
    assert out["agentic_pending_queries"] == []
    assert out["agentic_stop_reason"] == "model_stop"


async def test_retrieve_gap_stop_passthrough_no_call(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("stop 轮不应检索")
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", boom)
    state = {"messages": [], "agentic_round": 1, "agentic_pending_queries": [],
             "agentic_stop_reason": "model_stop", "trace": {"agentic_rag": {}}}
    out = await nodes.retrieve_knowledge(state)
    assert out["trace"]["agentic_rag"]["retrieved"] is False


# ---------------- 1.2 整图循环集成(D1/D6/D7/D9) ----------------

_STRONG = [
    {"id": 1, "question": "保修政策", "answer": "整机保修12个月,非人为损坏免费寄修。",
     "section_path": "政策/保修", "content_type": "policy", "rerank_score": 0.9},
    {"id": 2, "question": "寄修流程", "answer": "寄修运费由平台承担。",
     "section_path": "政策/寄修", "content_type": "policy", "rerank_score": 0.85},
]
_WEAK = [{"id": 9, "question": "无关", "answer": "无关内容", "section_path": "杂项",
          "content_type": "faq", "rerank_score": 0.1}]
_REPLY = "保修12个月,非人为损坏免费寄修[1]。"


def _loop_env(monkeypatch, search_fn, plan_fn, useful=True):
    stub_task(monkeypatch, task="product_knowledge")
    stub_query_understanding(monkeypatch)
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", search_fn)

    async def fake_check(*a, **k):
        return {"useful": useful, "reason": "证据充分" if useful else "证据自评失败"}
    monkeypatch.setattr(nodes.selfcheck, "check_sufficient", fake_check)
    monkeypatch.setattr(nodes.query_gap, "plan_gap_queries", plan_fn)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: ScriptedChatModel([AIMessage(content=_REPLY)]))
    records = {"low_conf": []}

    async def fake_low_conf(cid, raw, source, reason, retrieved_chunks=None):
        records["low_conf"].append({"source": source, "reason": reason,
                                    "retrieved_chunks": retrieved_chunks})
    monkeypatch.setattr(nodes.repository, "insert_low_confidence", fake_low_conf)

    async def fake_append(*a, **k):
        pass
    monkeypatch.setattr(nodes.repository, "append_message", fake_append)
    _enable(monkeypatch)
    monkeypatch.setattr(settings, "trust_boundary_enabled", False)
    monkeypatch.setattr(settings, "direct_query_enabled", False)
    return records


async def test_loop_recovers_on_second_round(monkeypatch):
    async def search(query, *a, **k):
        return _WEAK if query == "保修期内坏了怎么办" else _STRONG

    async def plan(**kw):
        return {"action": "requery", "focus": "缺寄修", "queries": ["寄修流程"], "stop_reason": ""}
    records = _loop_env(monkeypatch, search, plan)
    graph = build_graph(checkpointer=None)
    final = await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0))
    assert final["evidence_strong"] is True
    assert final["agentic_round"] == 1
    assert nodes.resolve_answer(final) == _REPLY
    assert records["low_conf"] == []
    ag = final["trace"]["agentic_rag"]
    assert ag["rounds"] == 1 and ag["queries"][0]["new_hit_ids"]


async def test_loop_exhausts_two_rounds_then_fallback(monkeypatch):
    async def search(query, *a, **k):
        return _WEAK

    async def plan(**kw):
        q = "补检A" if kw["round_no"] == 1 else "补检B"
        return {"action": "requery", "focus": "x", "queries": [q], "stop_reason": ""}
    records = _loop_env(monkeypatch, search, plan)
    graph = build_graph(checkpointer=None)
    final = await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0))
    assert final["evidence_strong"] is False
    assert final["agentic_round"] == 2  # 轮次封顶(D6)
    assert len(final["agentic_queries"]) == 2
    assert nodes.resolve_answer(final) == nodes.FALLBACK_REPLY
    reason = records["low_conf"][0]["reason"]
    assert "agentic_rounds=2" in reason and "补检A" in reason and "补检B" in reason  # D9


async def test_loop_gap_stop_falls_back(monkeypatch):
    async def search(query, *a, **k):
        return _WEAK

    async def plan(**kw):
        return {"action": "stop", "focus": "", "queries": [], "stop_reason": "model_stop"}
    records = _loop_env(monkeypatch, search, plan)
    graph = build_graph(checkpointer=None)
    final = await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0))
    assert final["evidence_strong"] is False
    assert nodes.resolve_answer(final) == nodes.FALLBACK_REPLY
    assert "agentic_stop=model_stop" in records["low_conf"][0]["reason"]


async def test_loop_milvus_down_round0_no_gap(monkeypatch):
    calls = {"gap": 0}

    async def search(query, *a, **k):
        raise retrieval.RetrievalUnavailable("unavailable")

    async def plan(**kw):
        calls["gap"] += 1
        return {"action": "requery", "focus": "", "queries": ["x"], "stop_reason": ""}
    records = _loop_env(monkeypatch, search, plan)
    graph = build_graph(checkpointer=None)
    final = await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0))
    assert final["fallback_source"] == "milvus_unavailable"
    assert calls["gap"] == 0  # 基础设施故障不补检(D7)


async def test_loop_milvus_down_gap_round_stops(monkeypatch):
    async def search(query, *a, **k):
        if query == "保修期内坏了怎么办":
            return _WEAK
        raise retrieval.RetrievalUnavailable("timeout")

    async def plan(**kw):
        return {"action": "requery", "focus": "", "queries": ["寄修流程"], "stop_reason": ""}
    records = _loop_env(monkeypatch, search, plan)
    graph = build_graph(checkpointer=None)
    final = await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0))
    assert final["fallback_source"] == "milvus_unavailable"
    assert final["agentic_round"] == 1  # 补检轮触发后故障,不再重试


async def test_loop_selfcheck_fault_no_retry(monkeypatch):
    calls = {"gap": 0}

    async def search(query, *a, **k):
        return _STRONG  # 置信度过闸,但 selfcheck 判故障

    async def plan(**kw):
        calls["gap"] += 1
        return {"action": "requery", "focus": "", "queries": ["x"], "stop_reason": ""}
    records = _loop_env(monkeypatch, search, plan, useful=False)
    graph = build_graph(checkpointer=None)
    final = await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0))
    assert final["fallback_source"] == "self_check"
    assert calls["gap"] == 0  # 裁判自身故障不补检(D7)


async def test_loop_state_persisted_in_checkpoint(monkeypatch):
    async def search(query, *a, **k):
        return _WEAK

    async def plan(**kw):
        q = "补检A" if kw["round_no"] == 1 else "补检B"
        return {"action": "requery", "focus": "x", "queries": [q], "stop_reason": ""}
    _loop_env(monkeypatch, search, plan)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "agentic-persist"},
              "recursion_limit": runtime.RECURSION_LIMIT}
    await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0), config)
    snap = await graph.aget_state(config)
    assert snap.values["agentic_round"] == 2
    assert snap.values["agentic_queries"] == ["补检A", "补检B"]
    assert snap.values["agentic_hits"]  # 累积证据随 checkpointer 持久化(resume 安全)


def test_recursion_limit_covers_worst_path():
    # 知识路最坏路径约 24 步(2 轮补检 + 满 ReAct),显式上限须留余量且不依赖默认 25。
    assert runtime.RECURSION_LIMIT == 40
    assert runtime.RECURSION_LIMIT >= 24


async def test_shadow_zero_extra_calls(monkeypatch):
    """D8:enabled=False + shadow=True 时弱证据请求零额外模型/检索调用,仅 trace 多影子字段。"""
    stub_task(monkeypatch, task="product_knowledge")
    stub_query_understanding(monkeypatch)
    counts = {"search": 0, "check": 0, "gap": 0}

    async def search(query, *a, **k):
        counts["search"] += 1
        return _WEAK

    async def check(*a, **k):
        counts["check"] += 1
        return {"useful": True, "reason": ""}

    async def plan(**kw):
        counts["gap"] += 1
        return {"action": "requery", "focus": "", "queries": ["x"], "stop_reason": ""}

    monkeypatch.setattr(nodes.retrieval, "search_knowledge", search)
    monkeypatch.setattr(nodes.selfcheck, "check_sufficient", check)
    monkeypatch.setattr(nodes.query_gap, "plan_gap_queries", plan)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: ScriptedChatModel([AIMessage(content="x")]))

    async def fake_low_conf(*a, **k):
        pass
    monkeypatch.setattr(nodes.repository, "insert_low_confidence", fake_low_conf)
    async def fake_append(*a, **k):
        pass
    monkeypatch.setattr(nodes.repository, "append_message", fake_append)
    monkeypatch.setattr(settings, "agentic_rag_enabled", False)
    monkeypatch.setattr(settings, "trust_boundary_enabled", False)
    monkeypatch.setattr(settings, "direct_query_enabled", False)
    graph = build_graph(checkpointer=None)
    final = await graph.ainvoke(_graph_input("u1", "保修期内坏了怎么办", 1, 1, "", 0))
    assert counts == {"search": 1, "check": 0, "gap": 0}  # 关闭态仅首轮检索,零补检/零自评
    assert final["evidence_strong"] is False
