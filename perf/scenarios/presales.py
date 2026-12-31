"""售前查询层前后对比压测（进程内、内存图、假模型固定 200ms）。

口径（与 perf/scenarios/order_direct.py 同一套隔离假设）：
- 复用 perf.fake_model：chat LLM 每次固定 200ms，不触网、不花 token；
  意图结构化输出对压测消息注入确定的 product/recommend 实体；
- 内存编译图（无 checkpointer），conversation_id=0，不产生会话/消息落库；
- 工具引擎与 MySQL 商品/库存查询全部真实；
- 对比三种模式：旧检索（query 关）/ 查询层（query 开）/ 查询层+偏好加权（双开），
  输出单请求 E2E、P95、chat/structured/工具调用次数、固定并发 RPS。
- 结论仅代表隔离环境/假模型口径，不代表线上。

用法（项目根）：python perf/scenarios/presales.py
"""
from __future__ import annotations

import asyncio
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perf.fake_model import (  # noqa: E402
    FakeStructuredRunnable, LatencyChatModel, install_fake_model)

install_fake_model()

import app.core.llm as llm  # noqa: E402

MESSAGE = "1500以内有什么猫砂盆推荐"


class PresalesPerfIntent(FakeStructuredRunnable):
    def _build(self, text):
        if getattr(self.schema, "__name__", "") == "TaskDecision" and MESSAGE in text:
            return self.schema(task="product_recommendation", keyword="猫砂盆",
                               budget_max=1500)
        return super()._build(text)


llm.structured = lambda schema, **kw: PresalesPerfIntent(schema)

# ---------------- 调用计数 ----------------
COUNTS = {"chat": 0, "structured": 0, "tool": 0}


def reset_counts():
    for key in COUNTS:
        COUNTS[key] = 0


_orig_agenerate = LatencyChatModel._agenerate


async def _count_chat(self, *args, **kwargs):
    COUNTS["chat"] += 1
    return await _orig_agenerate(self, *args, **kwargs)


LatencyChatModel._agenerate = _count_chat

_orig_s_ainvoke = FakeStructuredRunnable.ainvoke


async def _count_structured(self, *args, **kwargs):
    COUNTS["structured"] += 1
    return await _orig_s_ainvoke(self, *args, **kwargs)


FakeStructuredRunnable.ainvoke = _count_structured

from app.tools import engine as engine_mod  # noqa: E402

_orig_execute = engine_mod.execute_tool_call


async def _count_tool(tool_call, *args, **kwargs):
    COUNTS["tool"] += 1
    return await _orig_execute(tool_call, *args, **kwargs)


engine_mod.execute_tool_call = _count_tool

# ---------------- 编译内存图与输入 ----------------
from langchain_core.messages import HumanMessage  # noqa: E402

from app.config import settings  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.graph.nodes import resolve_answer  # noqa: E402

GRAPH = build_graph(checkpointer=None)


def make_input() -> dict:
    return {
        "messages": [HumanMessage(MESSAGE)],
        "user_id": "perf-presales", "conversation_id": 0,
        "steps": 0, "tokens_used": 0, "current_message_id": 0,
        "run_id": None, "control_version": 0,
        "answer": "", "suggested_actions": [], "evidence": "",
        "ticket_created": False, "ticket_no": "", "ticket_confirmed": False,
        "ticket_confirmation_valid": False, "ticket_error": "",
        "evidence_strong": False, "citations": [], "evidence_confidence": 0.0,
        "fallback_source": "", "retrieved_snapshot": [], "resolved_query": "",
        "task": "", "route_source_layer": "", "route_clarification": "",
        "route_decision": {}, "entities": {}, "execution_route": "", "route_reason": "",
        "order_id": "", "order_data": {},
        "refund_items": [], "refund_item": {}, "refund_description": "",
        "summary": "", "summary_upto_msg_id": 0, "layer1_from_msg_id": 0,
        "trace": None,
    }


async def run_once() -> tuple[float, dict, str]:
    reset_counts()
    t0 = time.perf_counter()
    final = await GRAPH.ainvoke(make_input())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, dict(COUNTS), resolve_answer(final)


def p95(samples: list[float]) -> float:
    if len(samples) < 2:
        return samples[0] if samples else 0.0
    return statistics.quantiles(samples, n=20)[18]


async def single_request(runs: int = 12):
    await run_once()  # warmup
    samples, last_counts, answer = [], None, ""
    for _ in range(runs):
        ms, counts, answer = await run_once()
        samples.append(ms)
        last_counts = counts
    return {
        "mean": statistics.mean(samples), "median": statistics.median(samples),
        "p95": p95(samples), "min": min(samples), "max": max(samples),
        "counts": last_counts, "answer": answer,
    }


async def throughput(concurrency: int = 20):
    t0 = time.perf_counter()
    results = await asyncio.gather(*[GRAPH.ainvoke(make_input())
                                     for _ in range(concurrency)])
    wall = time.perf_counter() - t0
    ok = sum(1 for r in results if resolve_answer(r))
    return {"concurrency": concurrency, "ok": ok,
            "wall_s": wall, "rps": ok / wall if wall else 0.0}


MODES = (
    ("旧检索(query关)", False, False),
    ("查询层(query开)", True, False),
    ("查询层+加权(双开)", True, True),
)


async def main():
    print(f"假模型固定延迟 200ms；消息：{MESSAGE!r}\n")
    report = {}
    for mode, query_enabled, rank_enabled in MODES:
        settings.presales_query_enabled = query_enabled
        settings.presales_rank_enabled = rank_enabled
        settings.presales_clarify_enabled = False
        single = await single_request()
        rps = await throughput()
        report[mode] = (single, rps)

    print("=" * 86)
    print("单请求 E2E（无并发，12 次统计，单位 ms）")
    print("=" * 86)
    print(f"{'模式':<22}{'均值':>9}{'中位':>9}{'P95':>9}{'最小':>9}{'最大':>9}")
    for mode, (single, _) in report.items():
        print(f"{mode:<22}{single['mean']:>9.1f}{single['median']:>9.1f}"
              f"{single['p95']:>9.1f}{single['min']:>9.1f}{single['max']:>9.1f}")

    print("\n" + "=" * 86)
    print("单次请求调用次数 / 并发 20 RPS")
    print("=" * 86)
    print(f"{'模式':<22}{'chat':>7}{'structured':>12}{'工具':>7}{'RPS':>9}")
    for mode, (single, rps) in report.items():
        c = single["counts"]
        print(f"{mode:<22}{c['chat']:>7}{c['structured']:>12}{c['tool']:>7}"
              f"{rps['rps']:>9.2f}")

    out = ROOT / "perf/reports/presales-query_stats.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "mean_ms", "median_ms", "p95_ms", "min_ms",
                         "max_ms", "chat", "structured", "tool", "rps20"])
        for mode, (single, rps) in report.items():
            c = single["counts"]
            writer.writerow([mode, f"{single['mean']:.1f}", f"{single['median']:.1f}",
                             f"{single['p95']:.1f}", f"{single['min']:.1f}",
                             f"{single['max']:.1f}", c["chat"], c["structured"],
                             c["tool"], f"{rps['rps']:.2f}"])
    print(f"\nCSV：{out}")
    print("口径：隔离环境/假模型/真实 MySQL 只读；不代表线上。")


if __name__ == "__main__":
    asyncio.run(main())
