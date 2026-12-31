"""售前推荐来源校验：商品选择与理由必须有本轮事实依据。"""
from app.core import provenance as p

CANDIDATES = [
    {"product_id": "P1001", "product_name": "智能猫砂盆", "spec": "标准装",
     "price": 899.0, "stock": 120, "warranty_months": 12},
    {"product_id": "P1003", "product_name": "简易猫砂盆", "spec": "家庭装",
     "price": 189.0, "stock": 300, "warranty_months": 6},
]


def test_structured_plan_accepts_candidate_and_true_reason():
    plan = {"recommendations": [
        {"product_id": "P1001", "reason_codes": ["top_ranked"]},
        {"product_id": "P1003", "reason_codes": ["lowest_price"]},
    ]}
    assert p.validate_plan(plan, CANDIDATES) == []


def test_structured_plan_rejects_product_outside_candidates():
    plan = {"recommendations": [{"product_id": "P9999", "reason_codes": []}]}
    assert any("P9999" in v for v in p.validate_plan(plan, CANDIDATES))


def test_structured_plan_rejects_reason_that_does_not_match_product():
    plan = {"recommendations": [
        {"product_id": "P1001", "reason_codes": ["lowest_price"]},
    ]}
    assert any("理由" in v for v in p.validate_plan(plan, CANDIDATES))


def test_requested_spec_reason_requires_matching_user_constraint():
    plan = {"recommendations": [
        {"product_id": "P1003", "reason_codes": ["matches_requested_spec"]},
    ]}
    assert p.validate_plan(plan, CANDIDATES, requested_spec="家庭装") == []
    assert p.validate_plan(plan, CANDIDATES, requested_spec="标准装")


def test_text_validator_catches_cross_product_price_and_spec():
    text = "P1001 售价 189元，家庭装。"
    violations = p.validate_recommendation(text, CANDIDATES)
    assert any("价格" in v for v in violations)
    assert any("规格" in v for v in violations)


def test_text_validator_allows_matching_facts():
    assert p.validate_recommendation("P1001 售价 899元，标准装。", CANDIDATES) == []


def test_renderer_uses_facts_from_selected_product_row():
    from app.graph.presales_flow import _RecommendationPlan, _render_recommendation

    plan = _RecommendationPlan.model_validate({"recommendations": [
        {"product_id": "P1001", "reason_codes": ["top_ranked"]},
    ]})
    answer = _render_recommendation(plan, CANDIDATES)
    assert "P1001 智能猫砂盆（标准装），价格 ¥899.00" in answer
    assert "189" not in answer and "家庭装" not in answer
    assert p.validate_recommendation(answer, CANDIDATES) == []


def test_empty_plan_rejected():
    assert p.validate_plan({"recommendations": []}, CANDIDATES)


def test_duplicate_product_selection_rejected():
    plan = {"recommendations": [
        {"product_id": "P1001", "reason_codes": ["top_ranked"]},
        {"product_id": "P1001", "reason_codes": []},
    ]}
    assert any("重复推荐" in v for v in p.validate_plan(plan, CANDIDATES))


def test_repair_hint_requests_selection_and_not_free_facts():
    hint = p.repair_hint(["商品号 P9999 不在本轮候选集合内"])
    assert "P9999" in hint
    assert "商品价格" in hint and "不要生成任何商品事实" in hint


def test_kb_evidence_binding_and_advice_fact_validation():
    kb_by_id = {
        "K1": {"evidence_id": "K1", "product_id": "P1001", "section_path": "说明书", "question": "噪音与清洗", "snippet": "运行静音且可拆洗"},
        "K2": {"evidence_id": "K2", "product_id": "P1003", "section_path": "说明书", "question": "材质", "snippet": "开放式结构"},
    }
    valid_plan = {"recommendations": [{
        "product_id": "P1001",
        "reason_codes": ["top_ranked"],
        "evidence_ids": ["K1"],
        "targeted_advice": "运行静音且可拆洗，适合多猫家庭",
    }]}
    assert p.validate_plan(valid_plan, CANDIDATES, kb_evidence_by_id=kb_by_id) == []

    # 跨商品引用证据：P1001 引用属于 P1003 的 K2
    cross_cite_plan = {"recommendations": [{
        "product_id": "P1001",
        "reason_codes": [],
        "evidence_ids": ["K2"],
        "targeted_advice": "开放式结构",
    }]}
    assert any("其他商品" in v for v in p.validate_plan(cross_cite_plan, CANDIDATES, kb_evidence_by_id=kb_by_id))

    # 推荐语中编造错误价格
    bad_price_plan = {"recommendations": [{
        "product_id": "P1001",
        "reason_codes": [],
        "evidence_ids": ["K1"],
        "targeted_advice": "只要 189元，非常划算",
    }]}
    assert any("事实违规" in v for v in p.validate_plan(bad_price_plan, CANDIDATES, kb_evidence_by_id=kb_by_id))
