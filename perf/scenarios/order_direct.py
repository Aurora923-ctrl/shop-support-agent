"""直查层前后对比压测（进程内、内存图、假模型固定 200ms）。

口径（与 docs/reports/性能压测报告.md 同一套隔离假设）：
- 复用 perf.fake_model：chat LLM 每次固定 200ms、embedding/rerank 本地假实现，不触网；
- 内存编译图（无 checkpointer），conversation_id=0，不产生会话/消息落库；
- 工具引擎、MySQL 业务查询、MCP 物流调用全部真实，审计写失败不影响执行；
- 对比 direct_query_enabled 关（ReAct）/ 开（直查）：单请求 E2E、chat/structured/工具
  调用次数、固定并发下的 RPS。

用法（项目根）：
  uv run python perf/scenarios/order_direct.py
"""
from __future__ import annotations

import asyncio
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ---------------- 安装假模型 ----------------
from perf.fake_model import (  # noqa: E402
    FakeStructuredRunnable, LatencyChatModel, install_fake_model)
install_fake_model()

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

# 压测消息：含"到哪"，假意图识别为 logistics/check_status，直查走订单+物流两步。
MESSAGE = "我的订单到哪了"


def make_input() -> dict:
    return {
        "messages": [HumanMessage(MESSAGE)],
        "user_id": "perf-direct", "conversation_id": 0,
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
    # 直查答复写在 answer 字段；ReAct 答复在最后一条 AIMessage，统一用 resolve_answer 提取。
    answer = resolve_answer(final)
    return elapsed_ms, dict(COUNTS), answer


# ---------------- 测量 ----------------

async def single_request(runs: int = 8):
    # warmup：触发连接池/工具懒加载，避免首请求污染
    await run_once()
    samples = []
    last_counts = None
    answer = ""
    for _ in range(runs):
        ms, counts, answer = await run_once()
        samples.append(ms)
        last_counts = counts
    return {
        "mean": statistics.mean(samples),
        "median": statistics.median(samples),
        "min": min(samples), "max": max(samples),
        "counts": last_counts, "answer": answer,
    }


async def throughput(concurrency: int = 20):
    reset_counts()
    t0 = time.perf_counter()
    results = await asyncio.gather(*[GRAPH.ainvoke(make_input())
                                    for _ in range(concurrency)])
    wall = time.perf_counter() - t0
    ok = sum(1 for r in results if resolve_answer(r))
    return {"concurrency": concurrency, "ok": ok,
            "wall_s": wall, "rps": ok / wall if wall else 0.0}


async def main():
    print(f"假模型固定延迟：{settings and '200ms'}；消息：{MESSAGE!r}\n")
    report = {}
    for mode, enabled in (("ReAct(直查关闭)", False), ("直查(开关开启)", True)):
        settings.direct_query_enabled = enabled
        single = await single_request()
        rps = await throughput()
        report[mode] = (single, rps)

    print("=" * 78)
    print("单请求 E2E（无并发，8 次统计，单位 ms）")
    print("=" * 78)
    print(f"{'模式':<18}{'均值':>10}{'中位':>10}{'最小':>10}{'最大':>10}")
    for mode, (single, _) in report.items():
        print(f"{mode:<18}{single['mean']:>10.1f}{single['median']:>10.1f}"
              f"{single['min']:>10.1f}{single['max']:>10.1f}")

    print("\n" + "=" * 78)
    print("单次请求调用次数")
    print("=" * 78)
    print(f"{'模式':<18}{'chat模型':>10}{'structured':>12}{'工具':>8}")
    for mode, (single, _) in report.items():
        c = single["counts"]
        print(f"{mode:<18}{c['chat']:>10}{c['structured']:>12}{c['tool']:>8}")

    print("\n" + "=" * 78)
    print("固定并发吞吐（20 并发，一次性 gather）")
    print("=" * 78)
    print(f"{'模式':<18}{'成功':>6}{'墙钟s':>10}{'RPS':>10}")
    for mode, (_, rps) in report.items():
        print(f"{mode:<18}{rps['ok']:>6}{rps['wall_s']:>10.2f}{rps['rps']:>10.2f}")

    print("\n直查答复预览：")
    print(report["直查(开关开启)"][0]["answer"])


if __name__ == "__main__":
    asyncio.run(main())
