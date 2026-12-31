"""把目录中的售前筛选事实同步到 MySQL 关系表，可重复执行。"""
import asyncio
import pathlib
import sys

from sqlalchemy import text

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.db.base import engine
from scripts.catalog_extended_data import (EXTENDED, GENERATED_CATEGORY_MAP, OLD_MODELS,
                                           OLD_TRADE_DATA)
from scripts.expand_catalog import CAT_NOUN, NUMERIC_SPECS
from scripts.generate_catalog import CATEGORIES

_BASE = {
    "P1001": "智能猫砂盆", "P1002": "智能猫砂盆", "P1003": "猫粮", "P1004": "猫粮",
    "P1005": "猫爬架", "P1006": "自动饮水机", "P1007": "自动饮水机", "P1008": "猫抓板",
}
_GENERATED_FEATURES = {
    "自动喂食器": (("摄像头", "摄像头"), ("定时", "定时功能")),
    "宠物摄像头": (("夜视", "夜视"),), "恒温加热垫": (("防水", "防水"),),
    "保暖猫窝": (("可拆洗", "可拆洗"),), "猫玩具": (("激光", "激光逗猫"),),
}


async def main() -> None:
    categories, features, specs = [], [], []
    for model, pid, _name, category, _price, _warranty, values, feats, _custom in EXTENDED:
        categories.append({"product_id": pid, "category": category})
        features.extend({"product_id": pid, "feature": feature} for feature in feats)
        specs.extend({"product_id": pid, "spec_key": key, "value": value}
                     for key, value in values.items() if key in NUMERIC_SPECS)
    for model, _name, category, feats, values, _custom in OLD_MODELS:
        pid = OLD_TRADE_DATA[model][0]
        categories.append({"product_id": pid, "category": category})
        features.extend({"product_id": pid, "feature": feature} for feature in feats)
        specs.extend({"product_id": pid, "spec_key": key, "value": value}
                     for key, value in values.items() if key in NUMERIC_SPECS)
    categories.extend({"product_id": pid, "category": category} for pid, category in _BASE.items())

    async with engine.begin() as conn:
        await conn.exec_driver_sql("""
            CREATE TABLE IF NOT EXISTS product_categories (
              product_id VARCHAR(32) NOT NULL, category VARCHAR(64) NOT NULL,
              PRIMARY KEY (product_id, category), KEY idx_product_categories_category (category, product_id),
              CONSTRAINT fk_product_categories_product FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""")
        await conn.exec_driver_sql("""
            CREATE TABLE IF NOT EXISTS product_features (
              product_id VARCHAR(32) NOT NULL, feature VARCHAR(64) NOT NULL,
              PRIMARY KEY (product_id, feature), KEY idx_product_features_feature (feature, product_id),
              CONSTRAINT fk_product_features_product FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""")
        await conn.exec_driver_sql("""
            CREATE TABLE IF NOT EXISTS product_numeric_specs (
              product_id VARCHAR(32) NOT NULL, spec_key VARCHAR(64) NOT NULL, value DECIMAL(12,3) NOT NULL,
              PRIMARY KEY (product_id, spec_key), KEY idx_product_numeric_specs_key_value (spec_key, value, product_id),
              CONSTRAINT fk_product_numeric_specs_product FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""")
        await conn.execute(text("DELETE FROM product_numeric_specs"))
        await conn.execute(text("DELETE FROM product_features"))
        await conn.execute(text("DELETE FROM product_categories"))
        existing = {row[0] for row in (await conn.execute(text("SELECT product_id FROM products"))).all()}
        generated_rows = (await conn.execute(
            text("SELECT product_id, name FROM products WHERE product_id LIKE 'P9%'"))).all()
        for source_category, _meta in CATEGORIES.items():
            category = GENERATED_CATEGORY_MAP.get(source_category, source_category)
            rows = generated_rows
            for pid, name in rows:
                if name.startswith(source_category + " "):
                    categories.append({"product_id": pid, "category": category})
                    suffix = name[len(source_category):]
                    for marker, feature in _GENERATED_FEATURES.get(source_category, ()):
                        if marker in suffix:
                            features.append({"product_id": pid, "feature": feature})
        categories = [row for row in categories if row["product_id"] in existing]
        features = [row for row in features if row["product_id"] in existing]
        specs = [row for row in specs if row["product_id"] in existing]
        await conn.execute(text("INSERT INTO product_categories(product_id, category) VALUES (:product_id, :category)"), categories)
        if features:
            await conn.execute(text("INSERT INTO product_features(product_id, feature) VALUES (:product_id, :feature)"), features)
        if specs:
            await conn.execute(text("INSERT INTO product_numeric_specs(product_id, spec_key, value) VALUES (:product_id, :spec_key, :value)"), specs)
    await engine.dispose()
    print(f"已同步 MySQL 售前筛选事实：类目 {len(categories)}，功能 {len(features)}，数值规格 {len(specs)}")


if __name__ == "__main__":
    asyncio.run(main())
