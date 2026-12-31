"""合成商品目录生成器的纯函数测试：规模、唯一性、可复现。"""
import re

from scripts.generate_catalog import CATEGORIES, build_rows


def test_default_catalog_shape_and_ids():
    rows = build_rows(24)
    assert len(rows) == 240
    assert {r["category"] for r in rows} == set(CATEGORIES)
    ids = [r["product_id"] for r in rows]
    assert len(set(ids)) == 240
    assert all(re.fullmatch(r"P9\d{4}", pid) for pid in ids)
    assert len({(r["name"], r["spec"]) for r in rows}) == 240


def test_catalog_is_reproducible():
    assert build_rows(24) == build_rows(24)


def test_extended_per_category_keeps_name_spec_unique():
    rows = build_rows(30)
    assert len(rows) == 300
    assert len({(r["name"], r["spec"]) for r in rows}) == 300
