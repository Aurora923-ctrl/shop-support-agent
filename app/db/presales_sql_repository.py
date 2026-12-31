"""Dedicated read-only executor for validated presales SQL capabilities."""
from __future__ import annotations

import asyncio
import json
import math
import re
from decimal import Decimal
from functools import lru_cache

from sqlalchemy import text
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.config import settings
from app.core.presales_sql_policy import (
    ValidatedPresalesSQL,
    is_validated_capability,
)


class PresalesSQLUnavailable(RuntimeError):
    pass


class PresalesSQLRejected(RuntimeError):
    pass


def _validate_runtime_grants(current_user: str, grants: list[str]) -> None:
    """Fail closed if deployment accidentally points at a broad business account."""
    if current_user.split("@", 1)[0].strip("`'").casefold() != "mewhelp_presales":
        raise PresalesSQLUnavailable("presales_account_invalid")
    expected = {
        f"grant select on mewhelp.{view} to "
        for view in (
            "v_presales_products", "v_presales_categories",
            "v_presales_features", "v_presales_numeric_specs",
        )
    }
    observed: set[str] = set()
    for raw in grants:
        grant = raw.casefold().replace("`", "").strip()
        if grant.startswith("grant usage on *.* to "):
            continue
        allowed_prefix = next((item for item in expected if grant.startswith(item)), None)
        if allowed_prefix is None:
            raise PresalesSQLUnavailable("presales_privileges_invalid")
        observed.add(allowed_prefix)
    if observed != expected:
        raise PresalesSQLUnavailable("presales_privileges_invalid")


_identity_verified = False


async def _assert_read_only_identity(conn, *, force: bool = False) -> None:
    global _identity_verified
    if _identity_verified and not force:
        return
    identity = await conn.scalar(text("SELECT CURRENT_USER()"))
    grants = [str(row[0]) for row in (await conn.execute(text("SHOW GRANTS"))).all()]
    _validate_runtime_grants(str(identity or ""), grants)
    _identity_verified = True


@lru_cache(maxsize=1)
def _engine() -> AsyncEngine:
    if not settings.presales_database_url:
        raise PresalesSQLUnavailable("presales_database_not_configured")
    if not settings.presales_database_url.startswith("mysql+asyncmy://"):
        raise PresalesSQLUnavailable("presales_database_driver_invalid")
    return create_async_engine(
        settings.presales_database_url,
        pool_pre_ping=True,
        pool_size=settings.presales_sql_pool_size,
        max_overflow=0,
        pool_timeout=settings.presales_sql_pool_timeout_ms / 1000,
    )


def _with_server_timeout(sql: str) -> str:
    if not sql[:6].casefold() == "select":
        raise PresalesSQLRejected("sql_statement_denied")
    millis = settings.presales_sql_db_timeout_ms
    return f"SELECT /*+ MAX_EXECUTION_TIME({millis}) */" + sql[6:]


def _byte_size(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def _validated_rows(query: ValidatedPresalesSQL, rows: list[dict]) -> dict:
    if _byte_size(rows) > settings.presales_sql_max_result_bytes:
        raise PresalesSQLRejected("result_too_large")
    if query.result_kind == "products":
        if len(rows) > (query.limit or settings.presales_max_candidates):
            raise PresalesSQLRejected("result_invalid")
        ids = []
        for row in rows:
            if set(row) != {"product_id"}:
                raise PresalesSQLRejected("result_invalid")
            product_id = str(row["product_id"] or "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", product_id):
                raise PresalesSQLRejected("result_invalid")
            ids.append(product_id)
        if len(ids) != len(set(ids)):
            raise PresalesSQLRejected("result_invalid")
        return {"kind": "products", "product_ids": ids}

    if len(rows) != 1 or set(rows[0]) != {"matched_count", "metric_value"}:
        raise PresalesSQLRejected("result_invalid")
    raw_count = rows[0]["matched_count"]
    if isinstance(raw_count, bool):
        raise PresalesSQLRejected("result_invalid")
    count = int(raw_count or 0)
    if count < 0 or Decimal(str(raw_count or 0)) != count:
        raise PresalesSQLRejected("result_invalid")
    raw_value = rows[0]["metric_value"]
    try:
        value = float(raw_value) if raw_value is not None else None
    except (TypeError, ValueError, OverflowError) as exc:
        raise PresalesSQLRejected("result_invalid") from exc
    if value is not None and not math.isfinite(value):
        raise PresalesSQLRejected("result_invalid")
    if query.aggregate_fn == "count":
        if value is None or value != count:
            raise PresalesSQLRejected("result_invalid")
    elif (count == 0) != (value is None):
        raise PresalesSQLRejected("result_invalid")
    if value is not None:
        max_value = (1_000_000_000 if query.aggregate_fn == "count" else
                     {"price": 10_000_000, "warranty_months": 120,
                      "stock": 10_000_000}.get(query.aggregate_field or "", 0))
        if not (0 <= value <= max_value):
            raise PresalesSQLRejected("result_invalid")
    return {
        "kind": "aggregate", "matched_count": count,
        "metric_value": value, "aggregate_fn": query.aggregate_fn,
        "aggregate_field": query.aggregate_field,
    }


async def _load_product_facts(conn, ids: list[str]) -> list[dict]:
    if not ids:
        return []
    bind_names = [f"id_{index}" for index in range(len(ids))]
    placeholders = ", ".join(f":{name}" for name in bind_names)
    sql = (
        "SELECT product_id, name AS product_name, spec, price, stock, warranty_months "
        f"FROM v_presales_products WHERE product_id IN ({placeholders})"
    )
    result = await conn.execute(
        text(_with_server_timeout(sql)), dict(zip(bind_names, ids)))
    facts = {str(row["product_id"]): dict(row) for row in result.mappings()}
    if set(facts) != set(ids):
        raise PresalesSQLRejected("result_fact_mismatch")
    for fact in facts.values():
        fact["price"] = float(fact["price"])
    return [facts[product_id] for product_id in ids]


async def load_products_by_ids(product_ids: list[str]) -> list[dict]:
    """固定商品 ID 权威回查；只读账号、视图和执行预算与 Text-to-SQL 共用。"""
    ids = list(dict.fromkeys(product_ids))
    if (not ids or len(ids) > settings.presales_max_candidates
            or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value) for value in ids)):
        raise PresalesSQLRejected("product_ids_invalid")
    engine = _engine()
    conn = None
    try:
        async with asyncio.timeout(settings.presales_sql_exec_timeout_ms / 1000):
            async with engine.connect() as conn:
                async with asyncio.timeout(settings.presales_sql_db_timeout_ms / 1000):
                    await _assert_read_only_identity(conn)
                    await conn.exec_driver_sql("START TRANSACTION READ ONLY")
                    rows = await _load_product_facts(conn, ids)
                    if _byte_size(rows) > settings.presales_sql_max_result_bytes:
                        raise PresalesSQLRejected("result_too_large")
                    await conn.commit()
                    return rows
    except TimeoutError as exc:
        if conn is not None:
            await conn.invalidate()
        raise PresalesSQLUnavailable("db_timeout") from exc
    except SQLAlchemyTimeoutError as exc:
        raise PresalesSQLUnavailable("db_timeout") from exc
    except asyncio.CancelledError:
        if conn is not None:
            await conn.invalidate()
        raise
    except PresalesSQLRejected:
        if conn is not None:
            await conn.rollback()
        raise
    except Exception as exc:
        if conn is not None:
            await conn.invalidate()
        raise PresalesSQLUnavailable("db_unavailable") from exc


async def execute_validated(query: ValidatedPresalesSQL) -> dict:
    """Execute one validated query under server/client budgets and validate shape."""
    if not isinstance(query, ValidatedPresalesSQL):
        raise TypeError("executor accepts only ValidatedPresalesSQL")
    if not is_validated_capability(query):
        raise TypeError("executor received a modified SQL validation capability")
    sql = _with_server_timeout(query.sql_template)
    engine = _engine()
    conn = None
    try:
        # The end-to-end DB budget includes waiting for a pool connection.
        async with asyncio.timeout(settings.presales_sql_exec_timeout_ms / 1000):
            async with engine.connect() as conn:
                async with asyncio.timeout(settings.presales_sql_db_timeout_ms / 1000):
                    await _assert_read_only_identity(conn)
                    await conn.exec_driver_sql("START TRANSACTION READ ONLY")
                    result = await conn.execute(text(sql), dict(query.parameters))
                    raw_rows = [dict(row) for row in result.mappings()]
                    payload = _validated_rows(query, raw_rows)
                    if query.result_kind == "products":
                        payload["candidates"] = await _load_product_facts(
                            conn, payload.pop("product_ids"))
                    if _byte_size(payload) > settings.presales_sql_max_result_bytes:
                        raise PresalesSQLRejected("result_too_large")
                    await conn.commit()
                    return payload
    except TimeoutError as exc:
        # Never return a connection to the pool while MySQL may still be
        # running a cancelled statement or holding a read-only transaction.
        if conn is not None:
            await conn.invalidate()
        raise PresalesSQLUnavailable("db_timeout") from exc
    except SQLAlchemyTimeoutError as exc:
        raise PresalesSQLUnavailable("db_timeout") from exc
    except asyncio.CancelledError:
        if conn is not None:
            await conn.invalidate()
        raise
    except PresalesSQLRejected:
        if conn is not None:
            await conn.rollback()
        raise
    except PresalesSQLUnavailable:
        if conn is not None:
            await conn.rollback()
        raise
    except Exception as exc:
        if conn is not None:
            await conn.invalidate()
        raise PresalesSQLUnavailable("db_unavailable") from exc
    except BaseException:
        if conn is not None:
            await conn.rollback()
        raise


async def dispose() -> None:
    global _identity_verified
    _identity_verified = False
    if _engine.cache_info().currsize:
        await _engine().dispose()
    _engine.cache_clear()


def _sanitize_vocab_items(rows: list, *, max_items: int = 100) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for row in rows:
        raw = str(row[0] or "")
        text_val = re.sub(r"[\r\n\t\x00-\x1f]+", " ", raw).strip()
        if not text_val or len(text_val) > 64 or text_val in seen:
            continue
        seen.add(text_val)
        cleaned.append(text_val)
        if len(cleaned) >= max_items:
            break
    return cleaned


async def load_catalog_vocabulary() -> dict[str, list[str]]:
    """从四张只读视图抽取脱敏后的封闭枚举词表（类目/功能/数值规格键）。"""
    engine = _engine()
    conn = None
    try:
        async with asyncio.timeout(settings.presales_sql_exec_timeout_ms / 1000):
            async with engine.connect() as conn:
                async with asyncio.timeout(settings.presales_sql_db_timeout_ms / 1000):
                    await _assert_read_only_identity(conn)
                    await conn.exec_driver_sql("START TRANSACTION READ ONLY")
                    queries = {
                        "categories": "SELECT DISTINCT category FROM v_presales_categories ORDER BY category LIMIT 100",
                        "features": "SELECT DISTINCT feature FROM v_presales_features ORDER BY feature LIMIT 100",
                        "numeric_spec_keys": "SELECT DISTINCT spec_key FROM v_presales_numeric_specs ORDER BY spec_key LIMIT 100",
                    }
                    vocab: dict[str, list[str]] = {}
                    for key, sql in queries.items():
                        rows = (await conn.execute(text(_with_server_timeout(sql)))).all()
                        vocab[key] = _sanitize_vocab_items(rows)
                    await conn.commit()
                    return vocab
    except TimeoutError as exc:
        if conn is not None:
            await conn.invalidate()
        raise PresalesSQLUnavailable("db_timeout") from exc
    except asyncio.CancelledError:
        if conn is not None:
            await conn.invalidate()
        raise
    except Exception as exc:
        if conn is not None:
            await conn.invalidate()
        raise PresalesSQLUnavailable("db_unavailable") from exc


async def check_ready() -> None:
    """Check the configured principal and required view columns without reading rows."""
    engine = _engine()
    async with asyncio.timeout(settings.presales_sql_ready_timeout_ms / 1000):
        async with engine.connect() as conn:
            await _assert_read_only_identity(conn, force=True)
            for view, columns in (
                ("v_presales_products", "product_id, name, spec, price, stock, warranty_months, is_custom, is_fresh, excludes_no_reason_return"),
                ("v_presales_categories", "product_id, category"),
                ("v_presales_features", "product_id, feature"),
                ("v_presales_numeric_specs", "product_id, spec_key, value"),
            ):
                await conn.execute(text(f"SELECT {columns} FROM {view} LIMIT 0"))
