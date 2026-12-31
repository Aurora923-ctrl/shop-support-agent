"""G0 步骤 0.6：扩展目录商品种子灌库（幂等，可重复执行）。

只清理 P2001–P2084 扩展目录范围，不触碰原有基础种子（P1001–P1008）
与用户后加的业务数据。策略与 scripts/seed_ecommerce.py 一致：
单事务内先按固定 id 清单删除（先子表后父表），再执行纯 INSERT。

用法：PYTHONPATH=. uv run python scripts/seed_catalog_extended.py
"""
import asyncio
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.db.base import engine
from scripts.catalog_extended_data import EXTENDED

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SEED_SQL = _ROOT / "sql" / "017_catalog_extended_seed.sql"
_PRODUCT_IDS = tuple(row[1] for row in EXTENDED)


def _in_list(values: tuple[str, ...]) -> str:
    """固定常量 id 清单、无外部输入，直接拼引号，安全。"""
    return ",".join(f"'{v}'" for v in values)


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
    return stmts


async def main() -> None:
    raw = _SEED_SQL.read_text(encoding="utf-8")
    insert_stmts = [s.strip() for s in _split_sql(raw) if s.strip()]
    async with engine.begin() as conn:
        await conn.exec_driver_sql(
            f"DELETE FROM inventory WHERE product_id IN ({_in_list(_PRODUCT_IDS)})")
        await conn.exec_driver_sql(
            f"DELETE FROM products WHERE product_id IN ({_in_list(_PRODUCT_IDS)})")
        for stmt in insert_stmts:
            await conn.exec_driver_sql(stmt)
    await engine.dispose()
    print(f"扩展目录种子已灌入: 商品 {len(_PRODUCT_IDS)} 个(P2001–P2084),库存同步")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"seed failed: {exc}", file=sys.stderr)
        sys.exit(1)
