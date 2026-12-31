import asyncio
from dataclasses import replace

import pytest

from app.core.presales_sql_policy import ValidatedPresalesSQL, validate_and_compile
from app.core.presales_sql_policy import is_validated_capability
from app.db.presales_sql_repository import (
    PresalesSQLRejected,
    PresalesSQLUnavailable,
    _with_server_timeout,
    _validate_runtime_grants,
    _validated_rows,
)
from app.db import presales_sql_repository as repository


def query(kind="products", fn=None, field=None, limit=5):
    if kind == "products":
        return validate_and_compile(
            "SELECT p.product_id FROM v_presales_products p LIMIT 5")
    metric = ("COUNT(DISTINCT p.product_id)" if fn == "count"
              else f"{fn.upper()}(p.{field})")
    return validate_and_compile(
        "SELECT COUNT(DISTINCT p.product_id) AS matched_count, "
        f"{metric} AS metric_value FROM v_presales_products p")


def test_product_result_contract_rejects_duplicates_and_extra_columns():
    with pytest.raises(PresalesSQLRejected, match="result_invalid"):
        _validated_rows(query(), [{"product_id": "P1"}, {"product_id": "P1"}])
    with pytest.raises(PresalesSQLRejected, match="result_invalid"):
        _validated_rows(query(), [{"product_id": "P1", "price": 1}])


def test_aggregate_result_contract_checks_count_and_numeric_value():
    aggregate = query("aggregate", "avg", "price", None)
    assert _validated_rows(aggregate, [{
        "matched_count": 2, "metric_value": 19.5,
    }])["metric_value"] == 19.5
    with pytest.raises(PresalesSQLRejected, match="result_invalid"):
        _validated_rows(aggregate, [{
            "matched_count": 0, "metric_value": 19.5,
        }])
    with pytest.raises(PresalesSQLRejected, match="result_invalid"):
        _validated_rows(aggregate, [{
            "matched_count": 1, "metric_value": float("nan"),
        }])


def test_count_result_must_match_the_matched_product_count():
    count = query("aggregate", "count", "product_id", None)
    assert _validated_rows(count, [{
        "matched_count": 0, "metric_value": 0,
    }])["matched_count"] == 0
    with pytest.raises(PresalesSQLRejected, match="result_invalid"):
        _validated_rows(count, [{
            "matched_count": 2, "metric_value": 1,
        }])


def test_server_timeout_is_added_by_executor_and_only_for_select(monkeypatch):
    monkeypatch.setattr("app.db.presales_sql_repository.settings.presales_sql_db_timeout_ms", 900)
    assert _with_server_timeout("SELECT p.product_id FROM v_presales_products p") == (
        "SELECT /*+ MAX_EXECUTION_TIME(900) */ p.product_id FROM v_presales_products p"
    )
    with pytest.raises(PresalesSQLRejected, match="sql_statement_denied"):
        _with_server_timeout("UPDATE products SET price=price")


def test_sanitize_vocab_items_strips_control_chars_and_bounds():
    from app.db.presales_sql_repository import _sanitize_vocab_items
    rows = [("看护摄像头\n",), ("看护摄像头",), ("",), ("x" * 70,), ("夜视\t功能",)]
    assert _sanitize_vocab_items(rows) == ["看护摄像头", "夜视 功能"]


def test_runtime_refuses_broad_or_incomplete_database_grants():
    grants = [
        "GRANT USAGE ON *.* TO `mewhelp_presales`@`%`",
        "GRANT SELECT ON `mewhelp`.`v_presales_products` TO `mewhelp_presales`@`%`",
        "GRANT SELECT ON `mewhelp`.`v_presales_categories` TO `mewhelp_presales`@`%`",
        "GRANT SELECT ON `mewhelp`.`v_presales_features` TO `mewhelp_presales`@`%`",
        "GRANT SELECT ON `mewhelp`.`v_presales_numeric_specs` TO `mewhelp_presales`@`%`",
    ]
    _validate_runtime_grants("mewhelp_presales@%", grants)
    with pytest.raises(PresalesSQLUnavailable, match="presales_account_invalid"):
        _validate_runtime_grants("root@%", grants)
    with pytest.raises(PresalesSQLUnavailable, match="presales_privileges_invalid"):
        _validate_runtime_grants("mewhelp_presales@%", grants + [
            "GRANT SELECT ON `mewhelp`.`products` TO `mewhelp_presales`@`%`",
        ])
    with pytest.raises(PresalesSQLUnavailable, match="presales_privileges_invalid"):
        _validate_runtime_grants("mewhelp_presales@%", grants[:-1])


def test_executor_capability_cannot_be_constructed_by_callers():
    with pytest.raises(TypeError, match="must be issued"):
        ValidatedPresalesSQL(
            sql_template="DROP TABLE products", parameters={},
            result_kind="products", aggregate_fn=None, aggregate_field=None,
            sort=(), limit=5, sql_fingerprint="x", schema_version="s1",
            policy_version="p1",
        )
    validated = query()
    assert is_validated_capability(validated)
    with pytest.raises(TypeError, match="must be issued"):
        replace(validated, sql_template="DROP TABLE products")
    object.__setattr__(validated, "sql_template", "DROP TABLE products")
    assert not is_validated_capability(validated)


@pytest.mark.asyncio
async def test_application_timeout_invalidates_in_flight_connection(monkeypatch):
    class Connection:
        invalidated = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def exec_driver_sql(self, _sql):
            return None

        async def execute(self, *_args, **_kwargs):
            await asyncio.sleep(0.1)

        async def invalidate(self):
            self.invalidated = True

        async def rollback(self):
            return None

    class Engine:
        def __init__(self, connection):
            self.connection = connection

        def connect(self):
            return self.connection

    connection = Connection()
    monkeypatch.setattr(repository, "_engine", lambda: Engine(connection))
    async def ready(_conn):
        return None
    monkeypatch.setattr(repository, "_assert_read_only_identity", ready)
    monkeypatch.setattr(repository.settings, "presales_sql_exec_timeout_ms", 30)
    monkeypatch.setattr(repository.settings, "presales_sql_db_timeout_ms", 1000)

    with pytest.raises(PresalesSQLUnavailable, match="db_timeout"):
        await repository.execute_validated(query())
    assert connection.invalidated
