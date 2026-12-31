"""Frozen raw-question acceptance set for the real Text-to-SQL + MySQL path."""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text

from app.config import settings
from app.core import presales_sql_generator, presales_sql_policy
from app.db import presales_sql_repository
from app.gateway import shutdown as gateway_shutdown
from app.gateway import startup as gateway_startup

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evals/datasets/baseline/presales_text_to_sql_v1.jsonl"
REPORT = ROOT / "data/baseline/reports/presales_text_to_sql_v1_report.json"


def _question(case: dict) -> str:
    turns = case.get("turns")
    if not turns:
        return case["query"]
    return "\n".join(f"用户第{index}轮原话：{turn}"
                     for index, turn in enumerate(turns, 1))


async def _run(case: dict) -> dict:
    generated = await presales_sql_generator.generate_sql(_question(case))
    row = {"id": case["id"], "family": case["family"],
           "generation_status": generated.status}
    if case.get("expected_status"):
        row["expected_status"] = case["expected_status"]
        row["result_match"] = generated.status == case["expected_status"]
        row["policy_accepted"] = generated.status == "needs_clarification"
        if not row["result_match"]:
            row["error_code"] = generated.error_code or "expected_clarification"
        return row
    if generated.status != "candidate":
        row["error_code"] = generated.error_code or generated.status
        return row
    try:
        actual = presales_sql_policy.validate_and_compile(
            generated.sql,
            schema_version=settings.presales_sql_schema_version,
            policy_version=settings.presales_sql_policy_version,
        )
        expected = presales_sql_policy.validate_and_compile(
            case["reference_sql"],
            schema_version=settings.presales_sql_schema_version,
            policy_version=settings.presales_sql_policy_version,
        )
        if actual.result_kind != case["kind"] or expected.result_kind != case["kind"]:
            row["error_code"] = "result_kind_mismatch"
            return row
        actual_payload = await presales_sql_repository.execute_validated(actual)
        expected_payload = await presales_sql_repository.execute_validated(expected)
        if case["kind"] == "products":
            actual_ids = [item["product_id"] for item in actual_payload["candidates"]]
            expected_ids = [item["product_id"] for item in expected_payload["candidates"]]
            row["result_match"] = actual_ids == expected_ids
            row["actual_count"] = len(actual_ids)
        else:
            actual_metric = actual_payload["metric_value"]
            expected_metric = expected_payload["metric_value"]
            row["result_match"] = (
                actual_payload["matched_count"] == expected_payload["matched_count"]
                and (actual_metric == expected_metric if actual_metric is None
                     or expected_metric is None
                     else abs(actual_metric - expected_metric) <= 0.01)
            )
            row["actual_count"] = actual_payload["matched_count"]
        row["sql_fingerprint"] = actual.sql_fingerprint
        row["policy_accepted"] = True
    except presales_sql_policy.SQLRejected as exc:
        row["policy_accepted"] = False
        row["error_code"] = str(exc)
    except presales_sql_repository.PresalesSQLRejected as exc:
        row["policy_accepted"] = True
        row["error_code"] = str(exc)
    except presales_sql_repository.PresalesSQLUnavailable as exc:
        row["policy_accepted"] = True
        row["error_code"] = str(exc)
    return row


async def main() -> int:
    await gateway_startup()
    try:
        cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8-sig").splitlines()
                 if line.strip()]
        rows = []
        for case in cases:
            result = await _run(case)
            rows.append(result)
            ok = (result.get("policy_accepted") is True
                  and result.get("result_match") is True)
            print(f"{'PASS' if ok else 'FAIL'} {case['id']} status={result.get('generation_status')}"
                  f" match={result.get('result_match', False)}"
                  f" error={result.get('error_code', '')}")
        passed = sum(item.get("policy_accepted") is True
                     and item.get("result_match") is True for item in rows)
        report = {
            "dataset": DATASET.name,
            "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "model": settings.chat_model,
            "generator_version": presales_sql_generator.GENERATOR_VERSION,
            "prompt_version": presales_sql_generator.PROMPT_VERSION,
            "schema_version": settings.presales_sql_schema_version,
            "policy_version": settings.presales_sql_policy_version,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "total": len(rows),
            "passed": passed,
            "passed_all": passed == len(rows),
            "cases": rows,
        }
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        print(f"结果：{passed}/{len(rows)}；报告：{REPORT.relative_to(ROOT)}")
        return 0 if passed == len(rows) else 1
    finally:
        await presales_sql_repository.dispose()
        await gateway_shutdown()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
