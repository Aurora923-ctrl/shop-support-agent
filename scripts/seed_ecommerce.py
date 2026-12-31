"""电商交易域种子数据灌库（幂等，可重复执行）。

策略：单个事务内先按固定 id 清单删除种子范围数据（先子表后父表），
再执行 sql/016_ecommerce_seed.sql 中的纯 INSERT。只清理种子 id，
不触碰用户后来添加的其他业务数据。

用法：uv run python scripts/seed_ecommerce.py
"""
import asyncio
import pathlib
import sys

# 直接以脚本路径运行时,把项目根插进 sys.path,否则找不到 app 包
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.db.base import engine

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SEED_SQL = _ROOT / "sql" / "016_ecommerce_seed.sql"

_PRODUCT_IDS = ("P1001", "P1002", "P1003", "P1004",
                "P1005", "P1006", "P1007", "P1008")
_ORDER_IDS = ("1001", "2002", "3001", "3002", "4001", "4002", "5001")
_TRACKING_NOS = ("SF1001000001", "SF2002000002", "SF3001000003",
                 "SF4002000004", "SF5001000005")


def _in_list(values: tuple[str, ...]) -> str:
    """这些 id 全部是仓库内固定常量、无外部输入，直接拼引号，安全。"""
    return ",".join(f"'{v}'" for v in values)


def _split_sql(sql: str) -> list[str]:
    """按分号切语句，跳过单引号字符串内的分号；先去掉整行 -- 注释。"""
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
        # 清理顺序：物流/退款/明细 → 订单 → 库存/商品
        await conn.exec_driver_sql(
            f"DELETE FROM logistics_events WHERE tracking_no IN ({_in_list(_TRACKING_NOS)})")
        await conn.exec_driver_sql(
            f"DELETE FROM refund_evidence WHERE order_id IN ({_in_list(_ORDER_IDS)})")
        await conn.exec_driver_sql(
            f"DELETE FROM order_items WHERE order_id IN ({_in_list(_ORDER_IDS)})")
        await conn.exec_driver_sql(
            f"DELETE FROM orders WHERE order_id IN ({_in_list(_ORDER_IDS)})")
        await conn.exec_driver_sql(
            f"DELETE FROM inventory WHERE product_id IN ({_in_list(_PRODUCT_IDS)})")
        await conn.exec_driver_sql(
            f"DELETE FROM products WHERE product_id IN ({_in_list(_PRODUCT_IDS)})")
        for stmt in insert_stmts:
            await conn.exec_driver_sql(stmt)

    await engine.dispose()
    print(
        f"种子数据已灌入: 商品 {len(_PRODUCT_IDS)} 个, 订单 {len(_ORDER_IDS)} 笔, "
        f"物流单号 {len(_TRACKING_NOS)} 个")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:  # 失败时打印原因并以非零码退出，便于 Makefile 发现
        print(f"seed failed: {exc}", file=sys.stderr)
        sys.exit(1)
