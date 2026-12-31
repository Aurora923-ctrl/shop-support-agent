"""4-arm ablation for Text-to-SQL: enum vocabulary injection x single-shot AST repair."""
from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.core import presales_sql_generator, presales_sql_policy
from app.db import presales_sql_repository
from app.gateway import shutdown as gateway_shutdown
from app.gateway import startup as gateway_startup

ROOT = Path(__file__).resolve().parents[2]
BASE_DATASET = ROOT / "evals/datasets/baseline/presales_text_to_sql_v1.jsonl"
LONG_TAIL_DATASET = ROOT / "evals/datasets/baseline/presales_text_to_sql_ablation_v1.jsonl"
REPORT_JSON = ROOT / "data/baseline/reports/presales_text_to_sql_ablation_report.json"
REPORT_MD = ROOT / "data/baseline/reports/presales_text_to_sql_ablation_report.md"

ARMS = (
    {"name": "baseline", "vocab": False, "repair": False},
    {"name": "vocab_only", "vocab": True, "repair": False},
    {"name": "repair_only", "vocab": False, "repair": True},
    {"name": "full", "vocab": True, "repair": True},
)


def _question(case: dict) -> str:
    turns = case.get("turns")
    if not turns:
        return case["query"]
    return "\n".join(f"用户第{index}轮原话：{turn}" for index, turn in enumerate(turns, 1))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return round(ordered[idx], 1)


async def _run_case(case: dict, *, vocab_enabled: bool, repair_enabled: bool) -> dict:
    started = time.monotonic()
    question_text = _question(case)
    generated = await presales_sql_generator.generate_sql(question_text)
    row = {
        "id": case["id"],
        "family": case["family"],
        "generation_status": generated.status,
        "repair_attempted": False,
        "repair_succeeded": False,
        "policy_accepted": False,
        "result_match": False,
    }
    if case.get("expected_status"):
        row["policy_accepted"] = generated.status == "needs_clarification"
        row["result_match"] = generated.status == case["expected_status"]
        row["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
        return row
    if generated.status != "candidate":
        row["error_code"] = generated.error_code or generated.status
        row["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
        return row

    validated = None
    try:
        validated = presales_sql_policy.validate_and_compile(
            generated.sql,
            schema_version=settings.presales_sql_schema_version,
            policy_version=settings.presales_sql_policy_version,
        )
    except presales_sql_policy.SQLRejected as exc:
        initial_code = str(exc)
        row["initial_error_code"] = initial_code
        if repair_enabled:
            row["repair_attempted"] = True
            repaired = await presales_sql_generator.repair_sql(
                question_text, generated.sql, initial_code,
                presales_sql_policy.repair_hint(initial_code),
            )
            if repaired.status == "candidate":
                try:
                    validated = presales_sql_policy.validate_and_compile(
                        repaired.sql,
                        schema_version=settings.presales_sql_schema_version,
                        policy_version=settings.presales_sql_policy_version,
                    )
                    row["repair_succeeded"] = True
                except presales_sql_policy.SQLRejected as exc2:
                    row["error_code"] = str(exc2)
            else:
                row["error_code"] = repaired.error_code or initial_code
        else:
            row["error_code"] = initial_code

    if validated is not None:
        row["policy_accepted"] = True
        try:
            expected = presales_sql_policy.validate_and_compile(
                case["reference_sql"],
                schema_version=settings.presales_sql_schema_version,
                policy_version=settings.presales_sql_policy_version,
            )
            if validated.result_kind != case["kind"] or expected.result_kind != case["kind"]:
                row["error_code"] = "result_kind_mismatch"
            else:
                actual_payload = await presales_sql_repository.execute_validated(validated)
                expected_payload = await presales_sql_repository.execute_validated(expected)
                if case["kind"] == "products":
                    actual_ids = [item["product_id"] for item in actual_payload["candidates"]]
                    expected_ids = [item["product_id"] for item in expected_payload["candidates"]]
                    row["result_match"] = actual_ids == expected_ids
                else:
                    am, em = actual_payload["metric_value"], expected_payload["metric_value"]
                    row["result_match"] = (
                        actual_payload["matched_count"] == expected_payload["matched_count"]
                        and (am == em if am is None or em is None else abs(am - em) <= 0.01)
                    )
        except Exception as exc:
            row["error_code"] = str(exc)

    row["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
    return row


async def _run_arm(arm: dict, cases: list[dict]) -> dict:
    settings.presales_sql_vocab_enabled = arm["vocab"]
    settings.presales_sql_self_repair_enabled = arm["repair"]
    presales_sql_generator._chain.cache_clear()
    presales_sql_generator._repair_chain.cache_clear()
    if arm["vocab"]:
        await presales_sql_generator.refresh_vocabulary(force=True)
    else:
        presales_sql_generator.clear_vocabulary_cache()

    rows = [await _run_case(c, vocab_enabled=arm["vocab"], repair_enabled=arm["repair"]) for c in cases]
    latencies = [r["latency_ms"] for r in rows]
    total = len(rows)
    accepted = sum(1 for r in rows if r["policy_accepted"])
    matched = sum(1 for r in rows if r["result_match"])
    repaired_try = sum(1 for r in rows if r["repair_attempted"])
    repaired_ok = sum(1 for r in rows if r["repair_succeeded"])
    return {
        "arm": arm["name"],
        "vocab_enabled": arm["vocab"],
        "repair_enabled": arm["repair"],
        "total": total,
        "policy_accepted": accepted,
        "policy_rejected": total - accepted,
        "result_match": matched,
        "pass_rate": round(matched / total, 4) if total else 0.0,
        "rejection_rate": round((total - accepted) / total, 4) if total else 0.0,
        "repair_attempted": repaired_try,
        "repair_succeeded": repaired_ok,
        "avg_ms": round(sum(latencies) / total, 1) if total else 0.0,
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "cases": rows,
    }


def _render_markdown(arms: list[dict]) -> str:
    lines = [
        "# 售前 Text-to-SQL 消融实验报告（枚举词表注入 × 单次策略自愈）",
        "",
        f"- 评测时间：{datetime.now(timezone.utc).isoformat()}",
        f"- 模型：`{settings.chat_model}`",
        "",
        "| 对照组 | 词表注入 | 策略自愈 | 策略通过 | 业务命中率 | 策略拦截率 | 自愈成功/触发 | P50 (ms) | P95 (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | {'是' if a['vocab_enabled'] else '否'} | "
            f"{'是' if a['repair_enabled'] else '否'} | "
            f"{a['policy_accepted']}/{a['total']} | {a['pass_rate']*100:.1f}% | "
            f"{a['rejection_rate']*100:.1f}% | {a['repair_succeeded']}/{a['repair_attempted']} | "
            f"{a['p50_ms']} | {a['p95_ms']} |"
        )
    return "\n".join(lines) + "\n"


async def main() -> int:
    await gateway_startup()
    orig_vocab = settings.presales_sql_vocab_enabled
    orig_repair = settings.presales_sql_self_repair_enabled
    try:
        cases = []
        for path in (BASE_DATASET, LONG_TAIL_DATASET):
            if path.exists():
                cases.extend(json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip())
        results = [await _run_arm(arm, cases) for arm in ARMS]
        report = {
            "model": settings.chat_model,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "total_cases": len(cases),
            "arms": results,
        }
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        REPORT_MD.write_text(_render_markdown(results), encoding="utf-8")
        print(_render_markdown(results))
        return 0
    finally:
        settings.presales_sql_vocab_enabled = orig_vocab
        settings.presales_sql_self_repair_enabled = orig_repair
        await presales_sql_repository.dispose()
        await gateway_shutdown()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
