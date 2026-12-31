"""Verify the deployed read-only presales MySQL account and views.

Set PRESALES_DATABASE_URL to a non-production test account before running.
This script never prints the DSN or query parameters.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError, TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.ext.asyncio import create_async_engine

load_dotenv(PROJECT_ROOT / ".env")

from app.config import settings
from app.core.presales_sql_policy import validate_and_compile
from app.db import presales_sql_repository


VIEWS = {
    "v_presales_products": "product_id, name, spec, price, stock, warranty_months, is_custom, is_fresh, excludes_no_reason_return",
    "v_presales_categories": "product_id, category",
    "v_presales_features": "product_id, feature",
    "v_presales_numeric_specs": "product_id, spec_key, value",
}
DENIED_READS = (
    "SELECT product_id FROM products LIMIT 1",
    "SELECT user_id FROM users LIMIT 1",
    "SELECT order_id FROM orders LIMIT 1",
    "SELECT case_id FROM refund_cases LIMIT 1",
    "SELECT cart_id FROM cart_drafts LIMIT 1",
    "SELECT User FROM mysql.user LIMIT 1",
)
DENIED_WRITES = (
    "UPDATE products SET price = price WHERE 1 = 0",
    "DELETE FROM products WHERE 1 = 0",
    "INSERT INTO products (product_id, name, spec, price) "
    "SELECT '__presales_permission_probe__', '', '', 0 WHERE 1 = 0",
    "CREATE TEMPORARY TABLE __presales_permission_probe (id INT)",
)


async def main() -> int:
    dsn = os.getenv("PRESALES_DATABASE_URL", "").strip()
    if not dsn.startswith("mysql+asyncmy://"):
        print("FAIL: configure a dedicated mysql+asyncmy PRESALES_DATABASE_URL")
        return 2
    engine = create_async_engine(dsn, pool_pre_ping=True, pool_size=1,
                                 max_overflow=0, pool_timeout=2)
    failures: list[str] = []
    try:
        async with engine.connect() as conn:
            version, identity = (await conn.execute(text(
                "SELECT VERSION(), CURRENT_USER()"))).one()
            print(f"MySQL version: {version}; account: {identity}")
            grants = [row[0] for row in (await conn.execute(
                text("SHOW GRANTS"))).all()]
            print("Grants:")
            for grant in grants:
                print(f"  {grant}")
            normalized = [grant.casefold() for grant in grants]
            allowed = {f"grant select on `mewhelp`.`{name}`" for name in VIEWS}
            for grant in normalized:
                if "grant usage on" in grant:
                    continue
                if not any(grant.startswith(item) for item in allowed):
                    failures.append(f"unexpected privilege grant: {grant}")

            for name, columns in VIEWS.items():
                try:
                    await conn.execute(text(f"SELECT {columns} FROM {name} LIMIT 1"))
                    print(f"PASS: select {name}")
                except SQLAlchemyError as exc:
                    await conn.rollback()
                    failures.append(f"view SELECT failed for {name}: {type(exc).__name__}")
                    print(f"FAIL: select {name} ({type(exc).__name__})")

            for sql in DENIED_READS + DENIED_WRITES:
                denied = False
                try:
                    result = await conn.execute(text(sql))
                    # If temporary-table privilege is unexpectedly granted,
                    # remove this empty probe immediately before failing.
                    if sql.startswith("CREATE TEMPORARY TABLE"):
                        await conn.execute(text(
                            "DROP TEMPORARY TABLE IF EXISTS __presales_permission_probe"))
                    if result.returns_rows:
                        result.fetchall()
                    failures.append(f"forbidden operation unexpectedly succeeded: {sql.split()[0]}")
                except SQLAlchemyError:
                    await conn.rollback()
                    denied = True
                if denied:
                    print(f"PASS: deny probe {sql.split()[0]}")
                else:
                    print(f"FAIL: deny probe {sql.split()[0]}")

            # SLEEP is intentionally rejected by the application AST policy.
            # Here it is a harmless live-server probe for MySQL's enforced
            # statement timeout, not a permitted application query shape.
            try:
                result = await conn.execute(text(
                    "SELECT /*+ MAX_EXECUTION_TIME(100) */ SLEEP(2)"))
                sleep_result = result.scalar_one_or_none()
                if sleep_result == 1:
                    print("PASS: server statement timeout interrupted query (SLEEP returned 1)")
                else:
                    failures.append("MAX_EXECUTION_TIME did not interrupt the probe")
                    print("FAIL: server statement timeout was not enforced")
            except SQLAlchemyError as exc:
                await conn.rollback()
                code = getattr(getattr(exc, "orig", None), "args", [None])[0]
                if code == 3024:
                    print("PASS: server statement timeout interrupted query (MySQL 3024)")
                else:
                    failures.append(f"timeout probe failed for unexpected reason: MySQL {code}")
                    print(f"FAIL: server statement timeout probe (MySQL {code})")
            try:
                recovered = await conn.scalar(text("SELECT 1"))
                if recovered == 1:
                    print("PASS: connection usable after server timeout")
                else:
                    failures.append("connection did not return expected value after timeout")
                    print("FAIL: connection recovery after server timeout")
            except SQLAlchemyError as exc:
                await conn.invalidate()
                failures.append(f"connection unusable after server timeout: {type(exc).__name__}")
                print(f"FAIL: connection recovery after server timeout ({type(exc).__name__})")

        pool_engine = create_async_engine(
            dsn, pool_size=1, max_overflow=0, pool_timeout=0.1)
        try:
            async with pool_engine.connect():
                try:
                    async with asyncio.timeout(1):
                        async with pool_engine.connect():
                            failures.append("connection pool exceeded its configured capacity")
                            print("FAIL: connection pool cap")
                except SQLAlchemyTimeoutError:
                    print("PASS: connection pool rejects excess checkout")
        finally:
            await pool_engine.dispose()

        cancel_engine = create_async_engine(
            dsn, pool_size=1, max_overflow=0, pool_timeout=1)
        try:
            async with cancel_engine.connect() as cancelled_conn:
                old_connection_id = await cancelled_conn.scalar(
                    text("SELECT CONNECTION_ID()"))
                pending = asyncio.create_task(cancelled_conn.execute(
                    text("SELECT SLEEP(2)")))
                await asyncio.sleep(0.1)
                pending.cancel()
                try:
                    await pending
                except asyncio.CancelledError:
                    await cancelled_conn.invalidate()
                    print("PASS: client cancellation invalidates in-flight connection")
                else:
                    failures.append("client cancellation did not cancel the query")
                    print("FAIL: client cancellation probe")
            async with cancel_engine.connect() as recovered_conn:
                new_connection_id, recovered_value = (await recovered_conn.execute(
                    text("SELECT CONNECTION_ID(), 1"))).one()
                if recovered_value == 1 and new_connection_id != old_connection_id:
                    print("PASS: cancelled connection replaced and pool recovered")
                else:
                    failures.append("pool reused the cancelled connection")
                    print("FAIL: cancelled connection recovery")
        finally:
            await cancel_engine.dispose()

        try:
            query = validate_and_compile(
                "SELECT p.product_id FROM v_presales_products p LIMIT 1",
                schema_version=settings.presales_sql_schema_version,
                policy_version=settings.presales_sql_policy_version,
            )
            payload = await presales_sql_repository.execute_validated(query)
            candidates = payload.get("candidates", [])
            if (len(candidates) <= 1
                    and len(str(payload).encode("utf-8")) <= settings.presales_sql_max_result_bytes):
                print("PASS: validated executor query and result limits")
            else:
                failures.append("validated executor exceeded row or byte limits")
                print("FAIL: validated executor result limits")
        except Exception as exc:
            failures.append(f"validated executor live query failed: {type(exc).__name__}")
            print(f"FAIL: validated executor live query ({type(exc).__name__})")

        try:
            await presales_sql_repository.check_ready()
            print("PASS: application readiness check")
        except Exception as exc:
            failures.append(f"application readiness check failed: {type(exc).__name__}")
            print(f"FAIL: application readiness check ({type(exc).__name__})")
    except Exception as exc:
        failures.append(f"verification could not complete: {type(exc).__name__}")
    finally:
        await engine.dispose()
    for failure in failures:
        print(f"FAIL: {failure}")
    print(f"{'FAIL' if failures else 'PASS'}: {len(failures)} failed check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
