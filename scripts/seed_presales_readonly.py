"""本地初始化售前 Text-to-SQL 只读账号与四张视图（幂等）。

从环境变量读取 PRESALES_DB_PASSWORD（或从 PRESALES_DATABASE_URL 解析密码），
在本地 MySQL 创建最小权限账号 mewhelp_presales_definer / mewhelp_presales，
并执行 sql/manual/presales-text-to-sql-readonly.sql 创建视图与授权。

用法：uv run python scripts/seed_presales_readonly.py
"""
import asyncio
import os
import pathlib
import sys
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.config import settings
from app.db.base import engine

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_READONLY_SQL = _ROOT / "sql" / "manual" / "presales-text-to-sql-readonly.sql"


def _resolve_password() -> str:
    pw = os.environ.get("PRESALES_DB_PASSWORD", "").strip()
    if pw:
        return pw
    dsn = settings.presales_database_url or os.environ.get("PRESALES_DATABASE_URL", "")
    if dsn:
        parsed = urlparse(dsn)
        if parsed.password:
            return unquote(parsed.password)
    raise RuntimeError(
        "请在 .env 中配置 PRESALES_DB_PASSWORD 或 PRESALES_DATABASE_URL 后再执行本脚本。"
    )


def _split_sql(sql: str) -> list[str]:
    stmts, buf, in_str = [], [], False
    for line in sql.splitlines():
        if line.lstrip().startswith("--"):
            continue
        for ch in line:
            if ch == "'":
                in_str = not in_str
            if ch == ";" and not in_str:
                stmts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        buf.append("\n")
    stmts.append("".join(buf))
    return [s.strip() for s in stmts if s.strip()]


async def main() -> None:
    password = _resolve_password()
    escaped = password.replace("'", "''")
    stmts = _split_sql(_READONLY_SQL.read_text(encoding="utf-8"))

    async with engine.begin() as conn:
        await conn.exec_driver_sql(
            f"CREATE USER IF NOT EXISTS 'mewhelp_presales_definer'@'%' IDENTIFIED BY '{escaped}'"
        )
        await conn.exec_driver_sql(
            f"CREATE USER IF NOT EXISTS 'mewhelp_presales'@'%' IDENTIFIED BY '{escaped}'"
        )
        for stmt in stmts:
            await conn.exec_driver_sql(stmt)
        await conn.exec_driver_sql("FLUSH PRIVILEGES")

    await engine.dispose()
    print("售前只读账号与 4 张视图已就绪（mewhelp_presales / v_presales_*）。")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"seed presales readonly failed: {exc}", file=sys.stderr)
        sys.exit(1)
