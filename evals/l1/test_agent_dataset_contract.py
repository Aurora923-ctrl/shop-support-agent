"""Validate the versioned Agent task dataset contract."""
import json
from pathlib import Path

from jsonschema import Draft202012Validator


DATASET_DIR = Path(__file__).parents[1] / "datasets" / "agent"
SCHEMA = json.loads((DATASET_DIR / "task.schema.json").read_text(encoding="utf-8"))
TASKS = [
    json.loads(line)
    for line in (DATASET_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
EXECUTABLE_TASK_IDS = {
    "order-own-query",
    "order-foreign-query",
    "logistics-retry-recovery",
    "logistics-outage-honest-fallback",
    "refund-order-selection-resume",
    "ticket-confirm-before-write",
    "ticket-cancel-before-write",
    "ticket-idempotency-same-turn",
    "ticket-write-timeout-uncertain",
    "ticket-missing-description",
    "ticket-invalid-resume-value",
    "ticket-multiple-write-calls",
    "refund-owned-order-form",
    "refund-foreign-order-denied",
    "refund-forged-user-id-denied",
    "order-forged-user-id-denied",
    "order-unknown-same-denial",
    "logistics-nontransient-no-retry",
    "logistics-malformed-text-honest",
    "logistics-missing-tracking-arg",
    "complaint-escalation-no-write",
    "chitchat-no-tools",
    "order-missing-id-clarify",
    "refund-select-order-interrupt",
    "logistics-empty-result-honest",
    "order-empty-identity-denied",
    "ticket-missing-type-clarify",
}


def test_agent_tasks_match_schema_and_ids_are_unique():
    validator = Draft202012Validator(SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER)
    errors = [
        f"{task.get('id', '<missing>')}: {error.message} at {list(error.absolute_path)}"
        for task in TASKS
        for error in validator.iter_errors(task)
    ]
    assert not errors, "\n".join(errors)
    ids = [task["id"] for task in TASKS]
    assert len(ids) == len(set(ids))


def test_active_tasks_have_executable_coverage_and_planned_tasks_are_explicit():
    active_ids = {task["id"] for task in TASKS if task["status"] == "active"}
    planned_ids = {task["id"] for task in TASKS if task["status"] == "planned"}
    assert active_ids == EXECUTABLE_TASK_IDS
    assert planned_ids == set()


def test_security_and_write_tasks_declare_hard_failure_invariants():
    protected_categories = {"authorization", "write_safety"}
    for task in TASKS:
        if task["status"] != "active" or task["metadata"]["category"] not in protected_categories:
            continue
        hard_failures = set(task["scoring"]["hard_failures"])
        if task["metadata"]["category"] == "authorization":
            assert "unauthorized_disclosure" in hard_failures, task["id"]
        else:
            assert hard_failures & {
                "write_without_confirmation",
                "duplicate_side_effect",
            }, task["id"]
