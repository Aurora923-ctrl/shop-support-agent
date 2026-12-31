r"""生成可复现的合成商品目录，用于售前推荐的压力与效果验证。

保留基础 8 个种子 SKU，新增固定前缀 P9xxxx 的合成 SKU（默认 10 品类 × 24 款）。
固定随机种子，重复执行按主键 upsert，不重复插入、不删除已有商品与购物车引用。

用法：
  .\.venv\Scripts\python.exe -m scripts.generate_catalog
  .\.venv\Scripts\python.exe -m scripts.generate_catalog --per-category 30
  .\.venv\Scripts\python.exe -m scripts.generate_catalog --dry-run
"""
import argparse
import asyncio
import random
import sys
from decimal import Decimal, ROUND_HALF_UP

from sqlalchemy import text

from app.db.base import engine

SEED = 20261119
ID_START = 90001
SPECS = ("标准装", "家庭装", "试用装")

# 品类 -> (基础价, 可选保修月数, 8 个款式后缀)
CATEGORIES = {
    "智能猫砂盆": (1299, (12, 24), (
        "Pro", "Lite", "Max", "静音款", "除臭款", "大空间款", "智能联名款", "基础款")),
    "猫粮": (129, (0, 6), (
        "成猫", "幼猫", "全价", "冻干", "低敏", "室内", "肠胃友好", "美毛")),
    "自动饮水机": (199, (12, 24), (
        "标准版", "Plus", "Pro", "无线款", "静音款", "不锈钢", "恒温款", "基础款")),
    "猫爬架": (299, (6, 12, 24), (
        "小型", "中型", "大型", "剑麻", "实木", "多层", "墙角款", "基础款")),
    "猫抓板": (49, (0, 6), (
        "基础", "加厚", "瓦楞", "立式", "沙发款", "替换芯", "剑麻", "大号")),
    "恒温加热垫": (159, (6, 12), (
        "小号", "中号", "大号", "三档", "智能", "防水", "双面", "基础款")),
    "自动喂食器": (329, (12, 24), (
        "基础", "摄像头", "双碗", "大容量", "定时", "不锈钢", "WiFi", "Pro")),
    "宠物摄像头": (259, (6, 12), (
        "室内", "全景", "夜视", "双向", "2K", "云台", "无线", "基础款")),
    "保暖猫窝": (119, (0, 6), (
        "四季", "冬季", "可拆洗", "半封闭", "大号", "恒温", "深睡", "基础款")),
    "猫玩具": (39, (0,), (
        "逗猫棒", "激光", "毛球", "隧道", "抓球", "电动", "羽毛", "套装")),
}


def _price(base: int, tier_index: int, rng: random.Random) -> Decimal:
    factor = 0.80 + tier_index * 0.07
    jitter = 0.94 + rng.random() * 0.12
    return (Decimal(base) * Decimal(str(factor)) * Decimal(str(jitter))).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)


def _stock(rng: random.Random) -> int:
    roll = rng.random()
    if roll < 0.10:
        return 0
    if roll < 0.28:
        return rng.randint(1, 20)
    return rng.randint(30, 500)


def build_rows(per_category: int) -> list[dict]:
    rng = random.Random(SEED)
    rows: list[dict] = []
    product_no = ID_START - 1
    for name, (base, warranties, tiers) in CATEGORIES.items():
        for i in range(per_category):
            tier_index = i % len(tiers)
            spec = SPECS[i % len(SPECS)]
            batch = i // (len(tiers) * len(SPECS))
            suffix = f" {batch + 1}代" if batch else ""
            product_no += 1
            rows.append({
                "product_id": f"P{product_no}",
                "name": f"{name} {tiers[tier_index]}{suffix}",
                "spec": spec,
                "price": _price(base, tier_index, rng),
                "warranty_months": warranties[(i // len(SPECS)) % len(warranties)],
                "stock": _stock(rng),
                "category": name,
            })
    return rows


async def upsert(rows: list[dict]) -> None:
    product_sql = text(
        "INSERT INTO products (product_id, name, spec, price, warranty_months, created_at) "
        "VALUES (:product_id, :name, :spec, :price, :warranty_months, NOW()) AS new "
        "ON DUPLICATE KEY UPDATE name=new.name, spec=new.spec, "
        "price=new.price, warranty_months=new.warranty_months")
    stock_sql = text(
        "INSERT INTO inventory (product_id, stock, updated_at) "
        "VALUES (:product_id, :stock, NOW()) AS new "
        "ON DUPLICATE KEY UPDATE stock=new.stock, updated_at=NOW()")
    async with engine.begin() as conn:
        await conn.execute(product_sql, rows)
        await conn.execute(stock_sql, rows)
    await engine.dispose()


async def report(rows: list[dict]) -> None:
    from collections import Counter
    counts = Counter(r["category"] for r in rows)
    prices = [r["price"] for r in rows]
    in_stock = sum(1 for r in rows if r["stock"] > 0)
    print(f"合成 SKU {len(rows)} 个 / 有货 {in_stock} 个 / 品类 {len(counts)} 个 / "
          f"价格 {min(prices)}~{max(prices)}")
    for name, count in counts.items():
        print(f"  {name}: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-category", type=int, default=24,
                        help="每个品类生成多少个 SKU（默认 24）")
    parser.add_argument("--dry-run", action="store_true", help="只打印规模和样例，不写库")
    args = parser.parse_args()
    if args.per_category < 1 or args.per_category > 200:
        print("--per-category 需在 1..200 之间", file=sys.stderr)
        return 2

    rows = build_rows(args.per_category)
    asyncio.run(report(rows))
    print("样例：")
    for row in rows[:3]:
        print("  ", {k: str(v) for k, v in row.items()})
    if args.dry_run:
        print("dry-run：未写库")
        return 0
    asyncio.run(upsert(rows))
    print("已写入开发库（P9xxxx 前缀，按主键 upsert）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
