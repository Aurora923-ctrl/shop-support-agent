import json
from pathlib import Path

from app.core.presales_sql_policy import validate_and_compile

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evals/datasets/baseline/presales_text_to_sql_v1.jsonl"


def test_frozen_dataset_has_twenty_cases_and_covers_core_query_families():
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    assert len(cases) >= 20
    assert len({case["id"] for case in cases}) == len(cases)
    families = {case["family"] for case in cases}
    assert {"price_filter", "feature_filter", "aggregate_average", "zero_result",
            "multi_turn", "clarification"} <= families
    assert any(len(case.get("turns", [])) >= 2 for case in cases)


def test_frozen_reference_sql_passes_the_current_query_contract():
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    sql_cases = [case for case in cases if "reference_sql" in case]
    assert len(sql_cases) >= 20
    for case in sql_cases:
        validated = validate_and_compile(case["reference_sql"])
        assert validated.result_kind == case["kind"], case["id"]


def test_public_presales_views_enforce_in_stock_scope_for_all_catalog_facts():
    ddl = (ROOT / "sql/manual/presales-text-to-sql-readonly.sql").read_text(
        encoding="utf-8")
    assert ddl.count("WHERE i.stock > 0") == 4
    dataset = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    in_stock_cases = [case for case in dataset
                      if case["id"] in {"PSQL-V1-012", "PSQL-V1-013"}]
    assert len(in_stock_cases) == 2
    assert all("stock > 0" not in case["reference_sql"] for case in in_stock_cases)
