import pytest

from app.core import presales_sql_generator as generator


def test_static_schema_adapter_has_no_database_reflection_or_sample_rows():
    database = generator._StaticSchemaDatabase()
    info = database.get_table_info(sorted(generator.TABLE_COLUMNS))
    assert "v_presales_products" in info
    assert "v_presales_numeric_specs" in info
    assert "sample" not in info.casefold()
    with pytest.raises(ValueError):
        database.get_table_info(["users"])


@pytest.mark.asyncio
async def test_generator_returns_only_candidate_sql(monkeypatch):
    class Chain:
        async def ainvoke(self, payload):
            assert "question" in payload
            assert set(payload["table_names_to_use"]) == set(generator.TABLE_COLUMNS)
            return "SELECT p.product_id FROM v_presales_products p"

    monkeypatch.setattr(generator, "_chain", lambda: Chain())
    result = await generator.generate_sql("预算500元以内的商品")
    assert result.status == "candidate"
    assert result.sql.startswith("SELECT")


@pytest.mark.asyncio
async def test_generator_treats_clarification_marker_as_non_sql(monkeypatch):
    class Chain:
        async def ainvoke(self, _payload):
            return "NEEDS_CLARIFICATION:请问您指哪一类商品？"

    monkeypatch.setattr(generator, "_chain", lambda: Chain())
    result = await generator.generate_sql("找一个合适的")
    assert result.status == "needs_clarification"
    assert result.clarification == "请问您指哪一类商品？"


@pytest.mark.asyncio
async def test_generator_timeout_fails_closed(monkeypatch):
    class Chain:
        async def ainvoke(self, _payload):
            raise TimeoutError

    monkeypatch.setattr(generator.settings, "presales_sql_generation_timeout_ms", 100)
    monkeypatch.setattr(generator, "_chain", lambda: Chain())
    result = await generator.generate_sql("查询商品")
    assert result.status == "timeout"
    assert result.sql == ""


def test_vocabulary_injection_respects_feature_flag(monkeypatch):
    generator.set_vocabulary({
        "categories": ["看护摄像头", "智能猫砂盆"],
        "features": ["夜视", "双向语音"],
        "numeric_spec_keys": ["猫砂容量"],
    })
    try:
        monkeypatch.setattr(generator.settings, "presales_sql_vocab_enabled", True)
        info_on = generator._StaticSchemaDatabase().get_table_info(sorted(generator.TABLE_COLUMNS))
        assert "看护摄像头" in info_on and "夜视" in info_on and "猫砂容量" in info_on

        monkeypatch.setattr(generator.settings, "presales_sql_vocab_enabled", False)
        info_off = generator._StaticSchemaDatabase().get_table_info(sorted(generator.TABLE_COLUMNS))
        assert "看护摄像头" not in info_off
    finally:
        generator.clear_vocabulary_cache()


@pytest.mark.asyncio
async def test_repair_sql_passes_only_policy_feedback(monkeypatch):
    class RepairChain:
        async def ainvoke(self, payload):
            assert payload["rejection_code"] == "sql_node_denied"
            assert "BETWEEN" in payload["repair_hint"]
            return "SELECT p.product_id FROM v_presales_products p WHERE p.price >= 100 AND p.price <= 500"

    monkeypatch.setattr(generator, "_repair_chain", lambda: RepairChain())
    res = await generator.repair_sql(
        "100到500元", "SELECT p.product_id FROM v_presales_products p WHERE p.price BETWEEN 100 AND 500",
        "sql_node_denied", "Remove BETWEEN",
    )
    assert res.status == "candidate"
    assert "p.price >= 100" in res.sql
