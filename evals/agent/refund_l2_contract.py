"""Validate the six-case refund business-L2 acceptance matrix."""
import json
from pathlib import Path


CASES_PATH = Path(__file__).resolve().parents[1] / "datasets" / "agent" / "refund_l2_cases.json"
REPORT_PATH = Path(__file__).resolve().parents[2] / "data" / "agent" / "reports" / "refund_l2_contract.json"
REQUIRED_IDS = {
    "refund-confirm-success",
    "refund-manual-review-handoff",
    "refund-missing-evidence-handoff",
    "refund-provider-explicit-failure",
    "refund-provider-unknown-reconcile",
    "refund-repeat-confirm-idempotent",
}


def load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def validate_cases(cases: list[dict] | None = None) -> dict:
    cases = cases if cases is not None else load_cases()
    ids = [case.get("id") for case in cases]
    errors = []
    if len(ids) != len(set(ids)):
        errors.append("duplicate_case_id")
    if set(ids) != REQUIRED_IDS:
        errors.append({
            "missing": sorted(REQUIRED_IDS - set(ids)),
            "extra": sorted(set(ids) - REQUIRED_IDS),
        })
    for case in cases:
        if not case.get("covered_by"):
            errors.append(f"missing_coverage:{case.get('id')}")
        if not case.get("expected"):
            errors.append(f"missing_expected:{case.get('id')}")
    return {
        "schema_version": "1.0",
        "case_count": len(cases),
        "required_case_count": len(REQUIRED_IDS),
        "passed": not errors,
        "errors": errors,
        "cases": cases,
    }


def write_report(result: dict | None = None) -> dict:
    result = result or validate_cases()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(write_report(), ensure_ascii=False, indent=2))
