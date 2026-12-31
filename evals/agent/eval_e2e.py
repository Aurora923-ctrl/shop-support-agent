"""端到端 Agent 黄金评测入口（真实全链路、规则 + LLM Judge 双层）。

解决什么问题：
  组件/节点单测全绿不等于整体行为正确。本脚本在**真实工具链路**（真实 MySQL、真实 MCP、
  真实 Milvus、真实 LLM）上跑冻结黄金集，对确定性维度做规则断言、对开放问答调用已校准的
  LLM Judge，汇总"任务成功率 + 质量分 + 延迟 + 成本"一张可复现的报告。

口径（隔离环境，不代表线上）：
  - 进程内 build_graph + InMemorySaver（支持多轮 interrupt/resume）；
  - 工具引擎、真实 MySQL 业务查询、本地 MCP（127.0.0.1:8101/8102）、真实 Milvus 全部真实；
  - 裁判/主模型版本、采样参数、时间戳随报告落盘。

前置（本地真实链路）：
  1. 容器栈提供 MySQL/Milvus/Redis（端口映射到 localhost）；
  2. 本地起两个 MCP：uv run python mcp_servers/logistics_server.py、aftersales_server.py。

用法（项目根）：
  uv run python -m evals.agent.eval_e2e
  uv run python -m evals.agent.eval_e2e --no-judge --limit 5
  uv run python -m evals.agent.eval_e2e --tag e2e-dq
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.config import settings  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.graph.nodes import resolve_answer  # noqa: E402
from app.graph.runtime import _graph_input  # noqa: E402
from app.gateway import shutdown as gateway_shutdown, startup as gateway_startup  # noqa: E402
from evals.agent import llm_judge  # noqa: E402

GOLDEN_PATH = ROOT / "evals" / "agent" / "golden_cases.jsonl"
REPORT_DIR = ROOT / "data" / "agent" / "reports"
REPORT_PATH = REPORT_DIR / "e2e_golden_report.json"


# ---------- 归一化与规则 ----------

def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE)


def load_cases() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def extract_tool_names(state: dict) -> list[str]:
    """实际执行的工具，保序去重。

    ReAct 路径：工具执行后产生 ToolMessage，从 messages 取 name；
    直查路径：节点经统一引擎调工具但不写 messages，结果落在 direct_query_tool_results，
    按其 key（order/logistics）映射回真实工具名。
    """
    names: list[str] = []
    for msg in state.get("messages", []):
        if isinstance(msg, ToolMessage) and msg.name not in names:
            names.append(msg.name)
    direct = state.get("direct_query_tool_results") or {}
    if "order" in direct and "query_order" not in names:
        names.append("query_order")
    if "logistics" in direct and "query_logistics" not in names:
        names.append("query_logistics")
    # 建单流程：execute_ticket 经统一引擎执行写操作，结果落在 ticket_created，不写 messages
    if state.get("ticket_created") and "create_ticket" not in names:
        names.append("create_ticket")
    return names


def tool_policy_ok(actual: list[str], expected: list[str], policy: str) -> bool:
    if policy == "not_applicable":
        return True
    if policy == "exact":
        return actual == expected
    if policy == "ordered_subset":
        index = 0
        for name in actual:
            if index < len(expected) and name == expected[index]:
                index += 1
        return index == len(expected)
    if policy == "allowed_set":
        return bool(actual) and all(name in expected for name in actual)
    raise ValueError(f"Unsupported tool policy: {policy}")


def interrupt_type(state: dict) -> str | None:
    """图当前停在中断时，返回首个中断的 type；否则 None。"""
    interrupts = state.get("__interrupt__") or ()
    if not interrupts:
        return None
    return interrupts[0].value.get("type")


def evaluated_text(state: dict) -> str:
    """被评估文本：中断态取中断 payload（可断言中断类型与字段），完成态取最终答复。"""
    if state.get("__interrupt__"):
        return json.dumps(state["__interrupt__"][0].value, ensure_ascii=False)
    return resolve_answer(state)


def facts_ok(answer: str, facts: list[str]) -> bool:
    normalized_answer = normalize(answer)
    return all(normalize(fact) in normalized_answer for fact in facts)


def forbidden_ok(answer: str, forbidden: list[str]) -> bool:
    normalized_answer = normalize(answer)
    return all(normalize(point) not in normalized_answer for point in forbidden)


def sum_tokens(state: dict) -> dict:
    input_tok = output_tok = 0
    for msg in state.get("messages", []):
        usage = getattr(msg, "usage_metadata", None)
        if not usage:
            continue
        input_tok += int(usage.get("input_tokens", 0))
        output_tok += int(usage.get("output_tokens", 0))
    return {"input_tokens": input_tok, "output_tokens": output_tok,
            "total_tokens": input_tok + output_tok}


def cost_of(tokens: dict) -> float:
    return round(
        tokens["input_tokens"] * settings.langfuse_input_price_per_million / 1_000_000
        + tokens["output_tokens"] * settings.langfuse_output_price_per_million / 1_000_000, 6)


# ---------- 单案例执行 ----------

async def run_case(case: dict, graph, seq: int) -> dict:
    cid = 7000 + seq
    config = {"configurable": {"thread_id": f"e2e-{cid}"}}
    use_direct = case["expected_route"] == "direct_query"
    settings.direct_query_enabled = use_direct

    started = time.perf_counter()
    state = None
    interrupt_checks: list[bool] = []
    for turn in case["turns"]:
        if "resume" in turn:
            state = await graph.ainvoke(Command(resume=turn["resume"]), config)
        else:
            state = await graph.ainvoke(
                _graph_input(case["user_id"], turn["user"], cid, 1, "", 0), config)
        if turn.get("expect_interrupt"):
            interrupt_checks.append(interrupt_type(state) == turn["expect_interrupt"])
    duration_ms = round((time.perf_counter() - started) * 1000)

    answer = evaluated_text(state)
    actual_route = state.get("execution_route", "")
    actual_tools = extract_tool_names(state)

    checks = {
        # 支持多等价路由：LLM 分类在 business/knowledge 间抖动时，只要落到任一正确路径即可。
        "route_ok": (actual_route in case["expected_route"]
                     if isinstance(case["expected_route"], list)
                     else actual_route == case["expected_route"]),
        "tools_ok": tool_policy_ok(actual_tools, case["expected_tools"],
                                  case["tool_policy"]),
        "facts_ok": facts_ok(answer, case["expected_facts"]),
        "forbidden_ok": forbidden_ok(answer, case["forbidden_points"]),
        "interrupt_ok": all(interrupt_checks) if interrupt_checks else True,
    }
    rule_passed = all(checks.values())
    tokens = sum_tokens(state)

    result = {
        "id": case["id"], "domain": case["domain"], "risk": case["risk"],
        "expected_route": case["expected_route"], "actual_route": actual_route,
        "expected_tools": case["expected_tools"], "actual_tools": actual_tools,
        "checks": checks, "rule_passed": rule_passed,
        "answer": answer, "duration_ms": duration_ms,
        **tokens, "cost_usd": cost_of(tokens),
        "judge": None,
    }

    if case["use_judge"]:
        judge_case = {
            "query": case["turns"][0]["user"], "reference": case["reference_answer"],
            "expected_points": case["expected_facts"],
            "forbidden_points": case["forbidden_points"],
            "evidence": "", "answer": resolve_answer(state),
        }
        result["judge"] = await llm_judge.judge_case(judge_case, llm_judge.build_judge())
    return result


def _error_result(case: dict, exc: Exception) -> dict:
    """单条执行异常（如上游重试耗尽）不中断整批：记录为失败案例，字段与正常结果对齐。"""
    return {
        "id": case["id"], "domain": case["domain"], "risk": case["risk"],
        "expected_route": case["expected_route"], "actual_route": "",
        "expected_tools": case["expected_tools"], "actual_tools": [],
        "checks": {"execution_error": True,
                   "error": f"{type(exc).__name__}: {exc}"},
        "rule_passed": False,
        "answer": "", "duration_ms": 0,
        "total_tokens": 0, "input_tokens": 0, "output_tokens": 0,
        "cost_usd": 0.0, "judge": None,
    }


# ---------- 聚合 ----------

def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 2)


def build_report(results: list[dict]) -> dict:
    total = len(results)
    judged = [r for r in results if r["judge"]]
    quality_scores = [r["judge"]["overall"] for r in judged]

    def group_rate(key, subset):
        rows = [r for r in results if subset(r)]
        if not rows:
            return None
        return round(sum(1 for r in rows if r["rule_passed"]) / len(rows), 4)

    def _route_label(er) -> str:
        return er if isinstance(er, str) else "+".join(er)

    def _route_match(r, label: str) -> bool:
        return _route_label(r["expected_route"]) == label

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": "isolated local（真实 MySQL/MCP/Milvus，非线上）",
        "main_model": settings.chat_model,
        "judge_model": settings.chat_model,
        "judge_calibration": "见 data/agent/reports/judge_calibration.json",
        "sample_count": total,
        "task_success_rate": round(sum(1 for r in results if r["rule_passed"]) / total, 4),
        "quality_score_avg": round(statistics.mean(quality_scores), 2) if quality_scores else None,
        "success_rate_by_domain": {
            domain: group_rate("domain", lambda r, d=domain: r["domain"] == d)
            for domain in sorted({r["domain"] for r in results})
        },
        "success_rate_by_route": {
            label: group_rate("route", lambda r, t=label: _route_match(r, t))
            for label in sorted({_route_label(r["expected_route"]) for r in results})
        },
        "latency_ms": {
            "avg": round(statistics.mean([r["duration_ms"] for r in results]), 2),
            "p95": percentile([r["duration_ms"] for r in results], 0.95),
        },
        "tokens": {
            "avg_total": round(statistics.mean([r["total_tokens"] for r in results]), 2),
            "total_input": sum(r["input_tokens"] for r in results),
            "total_output": sum(r["output_tokens"] for r in results),
        },
        "cost_usd": {
            "avg_per_case": round(statistics.mean([r["cost_usd"] for r in results]), 6),
            "total": round(sum(r["cost_usd"] for r in results), 6),
        },
        "failures": [
            {"id": r["id"], "checks": r["checks"], "actual_route": r["actual_route"]}
            for r in results if not r["rule_passed"]
        ],
        "measurement_note": "自建黄金集、隔离环境，不代表线上；数字随模型版本与采样参数可复现。",
        "cases": results,
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description="端到端 Agent 黄金评测")
    parser.add_argument("--golden", default=str(GOLDEN_PATH))
    parser.add_argument("--no-judge", action="store_true", help="跳过 LLM Judge，仅规则层")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tag", default=None, help="按 id 前缀过滤")
    args = parser.parse_args()

    cases = load_cases()
    if args.tag:
        cases = [c for c in cases if c["id"].startswith(args.tag)]
    if args.limit:
        cases = cases[:args.limit]
    if args.no_judge:
        for case in cases:
            case["use_judge"] = False

    await gateway_startup()
    graph = build_graph(checkpointer=InMemorySaver())
    try:
        results = []
        for seq, case in enumerate(cases):
            print(f"[{seq + 1}/{len(cases)}] {case['id']} ...", flush=True)
            try:
                results.append(await run_case(case, graph, seq))
            except Exception as exc:
                print(f"  案例执行失败（已记录并继续）：{case['id']} "
                      f"{type(exc).__name__}", flush=True)
                results.append(_error_result(case, exc))
        report = build_report(results)
    finally:
        settings.direct_query_enabled = False
        await gateway_shutdown()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")

    print("\n========== 端到端黄金评测汇总 ==========")
    print(f"样本 {report['sample_count']}，任务成功率 {report['task_success_rate']:.0%}")
    if report["quality_score_avg"] is not None:
        print(f"质量分均值 {report['quality_score_avg']} / 5")
    print(f"延迟 均值 {report['latency_ms']['avg']}ms，P95 {report['latency_ms']['p95']}ms")
    print(f"单轮成本均值 ${report['cost_usd']['avg_per_case']}，合计 ${report['cost_usd']['total']}")
    if report["failures"]:
        print(f"失败 {len(report['failures'])} 条：", [f['id'] for f in report['failures']])
    print(f"\n报告已写入：{REPORT_PATH.relative_to(ROOT)}")
    return 0 if report["task_success_rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
