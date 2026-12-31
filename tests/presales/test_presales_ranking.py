"""确定性偏好加权排序（2026-11-19 规格 D5）：纯函数，不触库不触模型。"""
import pytest

from app.graph import presales_flow as ps

CANDIDATES = [
    {"product_id": "P1001", "product_name": "智能猫砂盆", "spec": "标准装",
     "price": 899.0, "stock": 120, "warranty_months": 12},
    {"product_id": "P1002", "product_name": "半自动猫砂盆", "spec": "标准装",
     "price": 399.0, "stock": 80, "warranty_months": 12},
    {"product_id": "P1004", "product_name": "开放式猫砂盆", "spec": "试用装",
     "price": 99.0, "stock": 50, "warranty_months": 6},
]


def _state(**overrides):
    state = {"entities": {"keyword": "猫砂盆"}, "presales_candidates": CANDIDATES}
    state.update(overrides)
    return state


def _enable(monkeypatch, **weights):
    monkeypatch.setattr(ps.settings, "presales_rank_enabled", True)
    for key, value in weights.items():
        monkeypatch.setattr(ps.settings, f"presales_rank_weight_{key}", value)


def test_disabled_returns_unchanged(monkeypatch):
    monkeypatch.setattr(ps.settings, "presales_rank_enabled", False)
    ranked, scores = ps.rank_candidates(_state(), CANDIDATES)
    assert ranked == CANDIDATES and scores == []


def test_explicit_sort_skips_heuristic(monkeypatch):
    _enable(monkeypatch)
    state = _state(
        presales_sql_has_explicit_sort=True,
        presales_sql_sort=[{"field": "price", "order": "asc"}],
    )
    ranked, scores = ps.rank_candidates(state, CANDIDATES)
    assert ranked == CANDIDATES and scores == []


def test_deterministic_same_input_same_output(monkeypatch):
    _enable(monkeypatch)
    first, first_scores = ps.rank_candidates(_state(), CANDIDATES)
    second, second_scores = ps.rank_candidates(_state(), CANDIDATES)
    assert first == second and first_scores == second_scores


def test_default_weights_price_dominates(monkeypatch):
    _enable(monkeypatch)
    ranked, scores = ps.rank_candidates(_state(), CANDIDATES)
    # 默认权重下便宜且保修不差的 P1002 应排在最贵 P1001 之前
    ids = [c["product_id"] for c in ranked]
    assert ids.index("P1002") < ids.index("P1001")
    assert len(scores) == 3
    for item in scores:
        assert {"product_id", "price_score", "spec_score",
                "warranty_score", "stock_score", "score"} <= set(item)


def test_spec_preference_overrides_price(monkeypatch):
    _enable(monkeypatch, price=0.1, spec=0.9, warranty=0.0, stock=0.0)
    state = _state(entities={"keyword": "猫砂盆", "spec": "标准装"})
    ranked, _ = ps.rank_candidates(state, CANDIDATES)
    assert ranked[0]["spec"] == "标准装"
    assert ranked[-1]["product_id"] == "P1004"


def test_no_spec_preference_neutral(monkeypatch):
    _enable(monkeypatch, price=1.0, spec=1.0, warranty=0.0, stock=0.0)
    ranked, scores = ps.rank_candidates(_state(), CANDIDATES)
    assert all(item["spec_score"] == 0.5 for item in scores)
    assert [c["product_id"] for c in ranked] == ["P1004", "P1002", "P1001"]


def test_weights_configurable(monkeypatch):
    _enable(monkeypatch, price=0.0, spec=0.0, warranty=1.0, stock=0.0)
    ranked, _ = ps.rank_candidates(_state(), CANDIDATES)
    # 保修最长优先：P1001/P1002 同为 12 个月，同分按价格升序
    assert [c["product_id"] for c in ranked] == ["P1002", "P1001", "P1004"]


def test_single_candidate_price_score_one(monkeypatch):
    _enable(monkeypatch)
    ranked, scores = ps.rank_candidates(_state(), CANDIDATES[:1])
    assert len(ranked) == 1 and scores[0]["price_score"] == 1.0


def test_empty_candidates(monkeypatch):
    _enable(monkeypatch)
    ranked, scores = ps.rank_candidates(_state(), [])
    assert ranked == [] and scores == []


@pytest.mark.asyncio
async def test_recommend_reply_uses_ranked_order(monkeypatch):
    _enable(monkeypatch, price=0.0, spec=0.0, warranty=1.0, stock=0.0)
    monkeypatch.setattr(ps.settings, "presales_kb_enrichment_enabled", False)

    async def fake_generate(state, candidates):
        assert [c["product_id"] for c in candidates] == ["P1002", "P1001", "P1004"]
        return "推荐理由（假）"

    monkeypatch.setattr(ps, "_generate_recommendation", fake_generate)
    out = await ps.recommend_reply(_state())
    assert out["presales_rank_scores"]
    assert out["trace"]["presales_recommend"]["ranked"] is True
    assert out["answer"].index("P1002") < out["answer"].index("P1001")
