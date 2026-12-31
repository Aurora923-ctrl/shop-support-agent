"""将规格手册中的 13 个旧型号补入演示交易库（幂等，不删除其他商品）。

型号、名称、功能与规格来自 data/kb/product-specs.md；价格、质保及库存的
模拟口径见 scripts/catalog_extended_data.py 中的 OLD_TRADE_DATA。
"""
from __future__ import annotations

import asyncio
import sys
from decimal import Decimal

from sqlalchemy import bindparam, text

from app.db.base import engine
from scripts.catalog_extended_data import OLD_MODELS, OLD_TRADE_DATA
from scripts.expand_catalog import spec_phrase


def build_rows() -> list[dict]:
    rows = []
    for model, name, _category, _features, specs, custom in OLD_MODELS:
        product_id, price, warranty, stock = OLD_TRADE_DATA[model]
        spec = "/".join(spec_phrase(key, value) for key, value in specs.items())
        rows.append({
            "product_id": product_id,
            "model": model,
            "name": name,
            "spec": spec,
            "price": Decimal(str(price)),
            "warranty_months": warranty,
            "stock": stock,
            "is_custom": int(custom),
            "is_fresh": 0,
            "no_no_reason_return": int(custom),
            # 定制/生鲜政策标记根据现有目录规则确定；模拟价格不影响该标记。
            "policy_attributes_verified": 1,
        })
    return rows


async def main() -> None:
    rows = build_rows()
    bad = [r["model"] for r in rows if len(r["spec"]) > 64]
    if bad:
        raise ValueError(f"商品规格超过 products.spec 的 64 字符限制: {bad}")

    async with engine.begin() as conn:
        ids = [r["product_id"] for r in rows]
        existing = (await conn.execute(
            text("SELECT product_id, name FROM products WHERE product_id IN :ids")
            .bindparams(bindparam("ids", expanding=True)),
            {"ids": ids},
        )).all()
        expected_names = {r["product_id"]: r["name"] for r in rows}
        collisions = [pid for pid, name in existing if expected_names.get(pid) != name]
        if collisions:
            raise ValueError(f"商品 ID 已被其他商品占用，停止写入: {collisions}")

        await conn.execute(text(
            "INSERT INTO products "
            "(product_id,name,spec,price,warranty_months,is_custom,is_fresh,"
            "no_no_reason_return,policy_attributes_verified,created_at) "
            "VALUES (:product_id,:name,:spec,:price,:warranty_months,:is_custom,:is_fresh,"
            ":no_no_reason_return,:policy_attributes_verified,NOW()) AS new "
            "ON DUPLICATE KEY UPDATE name=new.name,spec=new.spec,price=new.price,"
            "warranty_months=new.warranty_months,is_custom=new.is_custom,"
            "is_fresh=new.is_fresh,no_no_reason_return=new.no_no_reason_return,"
            "policy_attributes_verified=new.policy_attributes_verified"
        ), rows)
        await conn.execute(text(
            "INSERT INTO inventory (product_id,stock,updated_at) "
            "VALUES (:product_id,:stock,NOW()) AS new "
            "ON DUPLICATE KEY UPDATE stock=new.stock,updated_at=NOW()"
        ), rows)

    async with engine.connect() as conn:
        saved = (await conn.execute(text(
            "SELECT p.product_id,p.name,p.spec,p.price,p.warranty_months,i.stock "
            "FROM products p JOIN inventory i USING(product_id) "
            "WHERE p.product_id BETWEEN 'P3001' AND 'P3013' ORDER BY p.product_id"
        ))).all()
    if len(saved) != len(rows):
        raise RuntimeError(f"写入后复核数量不符: expected={len(rows)}, actual={len(saved)}")
    print(f"旧型号商品与库存已同步: {len(saved)} 条（模拟价格/库存；P3001-P3013）")
    for row in saved:
        print(f"{row.product_id} {row.name} | ¥{row.price} | 库存 {row.stock}")
    await engine.dispose()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"seed failed: {exc}", file=sys.stderr)
        sys.exit(1)
