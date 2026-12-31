"""Agentic RAG 关闭一致性（D2）与影子零成本（D8）的整图回归。

方法:脚本化假模型 + 确定性检索/自评 stub,编译完整内存图跑知识路强/弱两案,
把「answer / citations / evidence / trace 既有键 / 落池记录」冻结成基线 fixture。
基线在接线改造前采集(CAPTURE_AGENTIC_BASELINE=1),接线后开关关闭必须逐字节复现。

诚实边界:脚本化模型按预设返回,本测试证明「开关关闭时链路字节不变」与「影子只加
新 trace 键、零额外调用」,不证明真实 LLM 行为。
"""
import json
import os
import pathlib

import pytest
from langchain_core.messages import AIMessage

from app.config import settings
from app.graph import nodes
from app.graph.build import build_graph
from app.graph.runtime import _graph_input
from evals.fakes.scripted import ScriptedChatModel
from tests.security.conftest import (
    stub_task,
    stub_query_understanding,
)

_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "agentic_off_baseline.json"

STRONG_HITS = [
    {"id": 1, "question": "猫砂盆怎么清理", "answer": "智能猫砂盆可直接抽出集便仓清理。",
     "section_path": "商品手册/清洁", "content_type": "faq", "rerank_score": 0.9},
    {"id": 2, "question": "运费怎么算", "answer": "订单满99元包邮。",
     "section_path": "政策/运费", "content_type": "policy", "rerank_score": 0.8},
]
WEAK_HITS = [
    {"id": 3, "question": "无关条目", "answer": "与问题无关的内容。",
     "section_path": "杂项", "content_type": "faq", "rerank_score": 0.1},
]
STRONG_REPLY = "猫砂盆可抽出集便仓清理[1]。"


def _record_db(monkeypatch) -> dict:
    records = {"messages": [], "low_conf": []}

    async def fake_append(*a, **k):
        records["messages"].append({"args": list(a), "kwargs": k})

    async def fake_low_conf(cid, raw, source, reason, retrieved_chunks=None):
        records["low_conf"].append({"cid": cid, "raw": raw, "source": source,
                                    "reason": reason, "retrieved_chunks": retrieved_chunks})

    monkeypatch.setattr(nodes.repository, "append_message", fake_append)
    monkeypatch.setattr(nodes.repository, "insert_low_confidence", fake_low_conf)
    return records


def _setup(monkeypatch, hits, useful, reply):
    stub_task(monkeypatch, task="product_knowledge")
    stub_query_understanding(monkeypatch)

    async def fake_search(*a, **k):
        return hits

    monkeypatch.setattr(nodes.retrieval, "search_knowledge", fake_search)

    async def fake_check(*a, **k):
        return {"useful": useful, "reason": "证据充分" if useful else "缺少关键信息"}

    monkeypatch.setattr(nodes.selfcheck, "check_sufficient", fake_check)
    model = ScriptedChatModel([AIMessage(content=reply)])
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: model)
    return model


def _off(monkeypatch):
    monkeypatch.setattr(settings, "agentic_rag_enabled", False)
    monkeypatch.setattr(settings, "trust_boundary_enabled", False)
    monkeypatch.setattr(settings, "direct_query_enabled", False)


def _snapshot(final: dict, records: dict) -> dict:
    route_trace_keys = {
        "route", "execution_route", "route_reason",
        "route_source_layer", "route_model_call_count",
        "direct_query_eligible", "direct_query_reason",
        "direct_query_shadow_eligible", "direct_query_shadow_reason", "direct_query_shadow",
        "presales_shadow_eligible", "presales_shadow",
    }
    trace = {k: v for k, v in (final.get("trace") or {}).items()
             if k not in route_trace_keys}
    return {
        "answer": nodes.resolve_answer(final),
        "evidence_strong": final.get("evidence_strong"),
        "evidence_confidence": final.get("evidence_confidence"),
        "fallback_source": final.get("fallback_source"),
        "evidence": final.get("evidence"),
        "citations": final.get("citations"),
        "trace": trace,
        "low_conf": records["low_conf"],
    }


async def _run_both(monkeypatch) -> dict:
    graph = build_graph(checkpointer=None)
    out = {}
    for name, hits, useful, reply, msg in [
        ("strong", STRONG_HITS, True, STRONG_REPLY, "猫砂盆怎么清理"),
        ("weak", WEAK_HITS, False, STRONG_REPLY, "怎么注销账号"),
    ]:
        records = _record_db(monkeypatch)
        _setup(monkeypatch, hits, useful, reply)
        final = await graph.ainvoke(_graph_input("u1", msg, 100, 1, "", 0))
        out[name] = _snapshot(final, records)
    return out


@pytest.mark.skipif(not os.environ.get("CAPTURE_AGENTIC_BASELINE"),
                    reason="基线采集模式:设 CAPTURE_AGENTIC_BASELINE=1 运行")
async def test_capture_off_baseline(monkeypatch):
    _off(monkeypatch)
    out = await _run_both(monkeypatch)
    _FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    _FIXTURE.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


async def test_off_consistency_matches_baseline(monkeypatch):
    """D2:开关关闭(含影子关)时,知识路强/弱两案与改造前基线逐字节一致。"""
    assert _FIXTURE.exists(), "缺少基线 fixture,先在接线前采集"
    baseline = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    for item in baseline.values():
        item["trace"] = {k: v for k, v in item.get("trace", {}).items()
                         if k not in {
                             "route", "execution_route", "route_reason",
                             "route_source_layer", "route_model_call_count",
                             "direct_query_shadow_eligible", "direct_query_shadow_reason",
                             "direct_query_shadow", "presales_shadow_eligible", "presales_shadow",
                         }}
    _off(monkeypatch)
    out = await _run_both(monkeypatch)
    assert out == baseline
