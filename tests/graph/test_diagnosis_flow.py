"""售后联合诊断子图：确定性准备、有界决策收口、门禁预填与路由接线。"""
from datetime import datetime, timedelta

import pytest
from langchain_core.messages import HumanMessage

from app.config import settings
from app.core import diagnosis_status as ds
from app.core.diagnosis_planner import DiagnosisDecision
from app.core.route_classifier import RouteProposal
from app.graph import diagnosis_flow, nodes
from app.graph.routing import route_after_sales_entry, route_diagnosis_prepare

FIXED_NOW = datetime(2026, 12, 29, 12, 0, 0)
FIRST_TEXT = "我的猫砂盆总是报错不转了，能修吗？"
FOLLOW_TEXT = "试了，还是不行"


def repo_facts(**overrides):
    facts = {
        "order_id": "1001",
        "user_id": "u-alice",
        "order_status": "已签收",
        "total_amount": "899.00",
        "tracking_no": "SF1001000001",
        "created_at": "2026-07-01T10:00:00",
        "delivered_at": "2026-07-03T15:00:00",
        "last_logistics_event_time": "2026-07-03T15:00:00",
        "last_logistics_status": "DELIVERED",
        "logistics_trace": ["已签收"],
        "items": [{
            "order_item_id": 11,
            "product_id": "P1001",
            "product_name": "智能猫砂盆",
            "quantity": 1,
            "unit_price": 899.0,
            "line_amount": "899.00",
            "product_price": 899.0,
            "warranty_months": 12,
            "is_custom": False,
            "is_fresh": False,
            "no_no_reason_return": False,
            "policy_attributes_verified": True,
        }],
    }
    facts.update(overrides)
    return facts


def make_state(text=FIRST_TEXT, **overrides):
    state = {
        "messages": [HumanMessage(text)],
        "user_id": "u-alice",
        "conversation_id": 12,
        "entities": {},
    }
    state.update(overrides)
    return state


@pytest.fixture
def patched(monkeypatch):
    calls = {
        "orders": [{"order_id": "1001", "product": "智能猫砂盆",
                    "status": "已签收", "amount": 899.0}],
        "facts": repo_facts(),
        "refund_owned": True,
        "notes": [],
        "audits": [],
        "fact_reads": 0,
    }

    async def fake_list(uid):
        return list(calls["orders"])

    async def fake_owns(uid, oid):
        return any(o["order_id"] == oid for o in calls["orders"])

    async def fake_owns_refundable(uid, oid):
        return calls["refund_owned"] and await fake_owns(uid, oid)

    async def fake_facts(oid):
        calls["fact_reads"] += 1
        return calls["facts"] if oid == "1001" else None

    async def fake_gather(**kwargs):
        return list(calls["notes"])

    async def fake_decide(**kwargs):
        return calls["decision"]

    async def fake_audit(*args, **kwargs):
        calls["audits"].append((args, kwargs))
        return 1

    monkeypatch.setattr(diagnosis_flow.business, "list_user_orders", fake_list)
    monkeypatch.setattr(diagnosis_flow.business, "owns_order", fake_owns)
    monkeypatch.setattr(diagnosis_flow.diagnosis_repository, "get_order_diagnosis_facts", fake_facts)
    monkeypatch.setattr(diagnosis_flow.planner, "gather_evidence", fake_gather)
    monkeypatch.setattr(diagnosis_flow.planner, "decide", fake_decide)
    monkeypatch.setattr(diagnosis_flow.engine, "audit_internal_event", fake_audit)
    monkeypatch.setattr(diagnosis_flow, "business_now", lambda: FIXED_NOW)
    return calls


def _recent_facts(calls):
    recent = (FIXED_NOW - timedelta(days=2)).isoformat(timespec="seconds")
    calls["facts"] = repo_facts(created_at=recent, delivered_at=recent,
                                last_logistics_event_time=recent)


# ---------------- 入口与条件边 ----------------

def test_entry_flag_off_falls_back_and_on_goes_diagnosis(monkeypatch):
    monkeypatch.setattr(settings, "diagnosis_enabled", False)
    assert route_after_sales_entry({}) == "fallback"
    monkeypatch.setattr(settings, "diagnosis_enabled", True)
    assert route_after_sales_entry({}) == "diagnosis"


def test_route_diagnosis_prepare_early_exit_or_decide():
    assert route_diagnosis_prepare({"diagnostic_decision": {"kind": "cancelled"}}) == "reply"
    assert route_diagnosis_prepare({"diagnostic_decision": {"kind": "failed"}}) == "reply"
    assert route_diagnosis_prepare({"diagnostic_decision": {}}) == "decide"


# ---------------- 确定性准备 ----------------

@pytest.mark.asyncio
async def test_prepare_single_order_no_question_and_flattens_facts(patched):
    out = await diagnosis_flow.prepare_diagnosis(make_state())
    case = out["diagnostic_case"]
    assert out["diagnostic_flow_status"] == ds.GATHERING
    assert case["order_id"] == "1001" and case["product_name"] == "智能猫砂盆"
    assert case["facts"]["delivered_at"] == "2026-07-03T15:00:00"
    assert case["facts"]["policy_attributes_verified"] is True
    assert case["refund_owned"] is True
    assert case["symptoms"] == [FIRST_TEXT]
    assert out["diagnostic_decision"] == {}


@pytest.mark.asyncio
async def test_prepare_multi_orders_picks_unique_keyword_match(patched, monkeypatch):
    patched["orders"] = [
        {"order_id": "1001", "product": "智能猫砂盆", "status": "已签收", "amount": 899.0},
        {"order_id": "2002", "product": "猫粮", "status": "已发货", "amount": 378.0},
    ]

    def boom(_payload):
        raise AssertionError("唯一匹配时不应弹订单选择")

    monkeypatch.setattr(diagnosis_flow, "interrupt", boom)
    out = await diagnosis_flow.prepare_diagnosis(make_state())
    assert out["diagnostic_case"]["order_id"] == "1001"


@pytest.mark.asyncio
async def test_prepare_interrupts_select_order_when_ambiguous(patched, monkeypatch):
    patched["orders"] = [
        {"order_id": "1001", "product": "智能猫砂盆", "status": "已签收", "amount": 899.0},
        {"order_id": "2002", "product": "猫粮", "status": "已发货", "amount": 378.0},
    ]
    seen = []

    def fake_interrupt(payload):
        seen.append(payload)
        return "1001"

    monkeypatch.setattr(diagnosis_flow, "interrupt", fake_interrupt)
    out = await diagnosis_flow.prepare_diagnosis(make_state("我买的东西坏了"))
    assert seen and seen[0]["type"] == "select_order"
    assert [o["order_id"] for o in seen[0]["orders"]] == ["1001", "2002"]
    assert out["diagnostic_case"]["order_id"] == "1001"


@pytest.mark.asyncio
async def test_prepare_no_orders_failed_reply_offers_handoff(patched):
    patched["orders"] = []
    out = await diagnosis_flow.prepare_diagnosis(make_state())
    assert out["diagnostic_flow_status"] == ds.FAILED
    assert out["diagnostic_decision"] == {"kind": "failed", "reason": "no_orders"}
    reply = await diagnosis_flow.diagnosis_reply(out)
    assert "没有查到您名下的订单" in reply["answer"]
    assert reply["suggested_actions"] == [{"type": "transfer_human"}]


@pytest.mark.asyncio
async def test_prepare_cancel_only_in_active_flow(patched):
    state = make_state("算了", diagnostic_flow_status=ds.TROUBLESHOOTING_PENDING,
                       diagnostic_case={"order_id": "1001", "stage": ds.TROUBLESHOOTING_PENDING})
    out = await diagnosis_flow.prepare_diagnosis(state)
    assert out["diagnostic_flow_status"] == ds.CANCELLED
    assert out["diagnostic_decision"] == {"kind": "cancelled"}
    reply = await diagnosis_flow.diagnosis_reply(out)
    assert "已取消本次售后诊断" in reply["answer"] and reply["suggested_actions"] == []


@pytest.mark.asyncio
async def test_prepare_reuses_active_case_without_reading_repository_again(patched):
    first = await diagnosis_flow.prepare_diagnosis(make_state())
    case = first["diagnostic_case"]
    case["stage"] = ds.TROUBLESHOOTING_PENDING
    case["suggested_step_ids"] = ["troubleshoot_2"]
    reads = patched["fact_reads"]
    state = make_state(
        FOLLOW_TEXT, diagnostic_flow_status=ds.TROUBLESHOOTING_PENDING,
        diagnostic_case=case, messages=[HumanMessage(FIRST_TEXT), HumanMessage(FOLLOW_TEXT)],
    )
    out = await diagnosis_flow.prepare_diagnosis(state)
    assert patched["fact_reads"] == reads  # 零重复查库
    assert out["diagnostic_case"]["order_id"] == "1001"
    assert out["trace"]["diagnosis"]["reused_case"] is True
    assert out["diagnostic_case"]["stage"] == ds.TROUBLESHOOTING_PENDING


# ---------------- 决策与门禁 ----------------

@pytest.mark.asyncio
async def test_initial_decision_renders_kb_steps_without_actions(patched):
    patched["decision"] = DiagnosisDecision(
        feedback="initial", symptom_summary="猫砂盆报错不转",
        chosen_step_ids=["troubleshoot_2"], proposed_action="none",
        reply_text="先别着急，我帮您核对订单并给出排查步骤。",
    )
    prep = await diagnosis_flow.prepare_diagnosis(make_state())
    dec = await diagnosis_flow.decide_diagnosis({**make_state(), **prep})
    assert dec["diagnostic_flow_status"] == ds.TROUBLESHOOTING_PENDING
    assert dec["diagnostic_case"]["suggested_step_ids"] == ["troubleshoot_2"]
    assert dec["diagnostic_decision"]["gate_stripped"] is False
    reply = await diagnosis_flow.diagnosis_reply(dec)
    assert "已核对订单 1001" in reply["answer"]
    assert "在保修期内" in reply["answer"]
    assert "清空废砂盒" in reply["answer"]
    assert reply["suggested_actions"] == []


@pytest.mark.asyncio
async def test_tried_failed_offers_prefilled_ticket_and_records_attempt(patched):
    patched["decision"] = DiagnosisDecision(
        feedback="initial", chosen_step_ids=["troubleshoot_2"], proposed_action="none")
    prep = await diagnosis_flow.prepare_diagnosis(make_state())
    dec1 = await diagnosis_flow.decide_diagnosis({**make_state(), **prep})
    case = dec1["diagnostic_case"]
    patched["decision"] = DiagnosisDecision(
        feedback="tried_failed", symptom_summary="猫砂盆持续报错不转",
        chosen_step_ids=[], proposed_action="create_ticket", reply_text="已帮您整理好售后工单信息。")
    state2 = make_state(
        FOLLOW_TEXT, diagnostic_flow_status=dec1["diagnostic_flow_status"],
        diagnostic_case=case, messages=[HumanMessage(FIRST_TEXT), HumanMessage(FOLLOW_TEXT)],
    )
    dec2 = await diagnosis_flow.decide_diagnosis(state2)
    assert dec2["diagnostic_flow_status"] == ds.RESOLUTION_READY
    case2 = dec2["diagnostic_case"]
    assert case2["step_attempts"] == ["troubleshoot_2"]
    assert dec2["diagnostic_decision"]["action"] == "create_ticket"
    reply = await diagnosis_flow.diagnosis_reply(dec2)
    assert reply["suggested_actions"][0]["type"] == "create_ticket"
    assert reply["suggested_actions"][0]["draft"]["ticket_type"] == "售后"
    desc = reply["suggested_actions"][0]["draft"]["description"]
    assert "订单1001" in desc and "智能猫砂盆" in desc and "猫砂盆报错" in desc
    assert "申请保修/寄修" in desc
    assert patched["audits"], "预填工单交接应写一条审计"


@pytest.mark.asyncio
async def test_quality_refund_form_offered_when_owned_and_recent_delivery(patched):
    _recent_facts(patched)
    patched["decision"] = DiagnosisDecision(
        feedback="initial", chosen_step_ids=["troubleshoot_2"], proposed_action="none")
    prep = await diagnosis_flow.prepare_diagnosis(make_state())
    dec1 = await diagnosis_flow.decide_diagnosis({**make_state(), **prep})
    assert "quality_refund_form" in dec1["diagnostic_case"]["allowed_actions"]
    case = dec1["diagnostic_case"]
    patched["decision"] = DiagnosisDecision(
        feedback="tried_failed", symptom_summary="猫砂盆报错不转",
        chosen_step_ids=[], proposed_action="quality_refund_form")
    state2 = make_state(FOLLOW_TEXT, diagnostic_flow_status=dec1["diagnostic_flow_status"],
                        diagnostic_case=case)
    dec2 = await diagnosis_flow.decide_diagnosis(state2)
    assert dec2["diagnostic_decision"]["action"] == "quality_refund_form"
    reply = await diagnosis_flow.diagnosis_reply({**state2, **dec2})
    action = reply["suggested_actions"][0]
    assert action["type"] == "quality_refund_form"
    draft = action["draft"]
    assert draft["order_id"] == "1001" and draft["order_item_id"] == 11
    assert draft["conversation_id"] == 12 and draft["item_options"]
    assert len(draft["description"]) >= 4
    assert patched["audits"], "quality refund 交接应写一条审计"


@pytest.mark.asyncio
async def test_gate_strips_proposed_action_outside_allowlist(patched):
    patched["decision"] = DiagnosisDecision(
        feedback="initial", chosen_step_ids=["troubleshoot_2"], proposed_action="none")
    prep = await diagnosis_flow.prepare_diagnosis(make_state())
    dec1 = await diagnosis_flow.decide_diagnosis({**make_state(), **prep})
    case = dec1["diagnostic_case"]
    patched["decision"] = DiagnosisDecision(
        feedback="tried_failed", chosen_step_ids=[], proposed_action="quality_refund_form")
    state2 = make_state(FOLLOW_TEXT, diagnostic_flow_status=dec1["diagnostic_flow_status"],
                        diagnostic_case=case)
    dec2 = await diagnosis_flow.decide_diagnosis(state2)
    assert dec2["diagnostic_decision"]["action"] == "none"
    assert dec2["diagnostic_decision"]["gate_stripped"] is True
    reply = await diagnosis_flow.diagnosis_reply({**state2, **dec2})
    assert all(a["type"] != "quality_refund_form" for a in reply["suggested_actions"])


@pytest.mark.asyncio
async def test_refund_not_owned_blocks_quality_refund_card(patched):
    _recent_facts(patched)
    patched["decision"] = DiagnosisDecision(
        feedback="initial", chosen_step_ids=["troubleshoot_2"], proposed_action="none")
    prep = await diagnosis_flow.prepare_diagnosis(make_state())
    prep["diagnostic_case"]["refund_owned"] = False
    dec1 = await diagnosis_flow.decide_diagnosis({**make_state(), **prep})
    assert dec1["diagnostic_case"]["refund_owned"] is False
    assert "quality_refund_form" not in dec1["diagnostic_case"]["allowed_actions"]
    case = dec1["diagnostic_case"]
    patched["decision"] = DiagnosisDecision(
        feedback="tried_failed", chosen_step_ids=[], proposed_action="quality_refund_form")
    state2 = make_state(FOLLOW_TEXT, diagnostic_flow_status=dec1["diagnostic_flow_status"],
                        diagnostic_case=case)
    dec2 = await diagnosis_flow.decide_diagnosis(state2)
    assert dec2["diagnostic_decision"]["action"] == "none"
    reply = await diagnosis_flow.diagnosis_reply({**state2, **dec2})
    assert all(a["type"] != "quality_refund_form" for a in reply["suggested_actions"])


@pytest.mark.asyncio
async def test_model_failure_falls_back_to_deterministic_reply(patched, monkeypatch):
    patched["decision"] = DiagnosisDecision(
        feedback="initial", chosen_step_ids=["troubleshoot_2"], proposed_action="none")
    prep = await diagnosis_flow.prepare_diagnosis(make_state())
    dec1 = await diagnosis_flow.decide_diagnosis({**make_state(), **prep})
    case = dec1["diagnostic_case"]

    async def broken_decide(**kwargs):
        raise RuntimeError("model down")

    monkeypatch.setattr(diagnosis_flow.planner, "decide", broken_decide)
    state2 = make_state(FOLLOW_TEXT, diagnostic_flow_status=dec1["diagnostic_flow_status"],
                        diagnostic_case=case)
    dec2 = await diagnosis_flow.decide_diagnosis(state2)
    assert dec2["diagnostic_decision"]["action"] == "none"
    assert dec2["diagnostic_decision"]["feedback"] == "tried_failed"
    reply = await diagnosis_flow.diagnosis_reply(dec2)
    assert "转接人工客服" in reply["answer"]
    assert reply["suggested_actions"] == [{"type": "transfer_human"}]


# ---------------- 路由接线：任务切换归档 ----------------

@pytest.mark.asyncio
async def test_route_request_archives_active_diagnosis_on_topic_switch(monkeypatch):
    async def fake_classify(query, history="", workflow_state=""):
        return RouteProposal(execution_route="complaint",
                             resolved_query="我要投诉")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    state = make_state(
        "我要投诉", diagnostic_flow_status=ds.TROUBLESHOOTING_PENDING,
        diagnostic_case={"order_id": "1001", "stage": ds.TROUBLESHOOTING_PENDING})
    out = await nodes.route_request(state)
    assert out["execution_route"] == "complaint"
    assert out["diagnostic_flow_status"] == ds.ARCHIVED
    assert out["diagnostic_case"] == {}


@pytest.mark.asyncio
async def test_route_request_keeps_active_diagnosis_on_same_flow(monkeypatch):
    async def fake_classify(query, history="", workflow_state=""):
        return RouteProposal(execution_route="repair_or_warranty",
                             resolved_query="猫砂盆试了还是报错")

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    state = make_state(
        "猫砂盆试了还是报错", diagnostic_flow_status=ds.TROUBLESHOOTING_PENDING,
        diagnostic_case={"order_id": "1001", "stage": ds.TROUBLESHOOTING_PENDING})
    out = await nodes.route_request(state)
    assert out["execution_route"] == "repair_or_warranty"
    assert "diagnostic_flow_status" not in out or out["diagnostic_flow_status"] != ds.ARCHIVED


@pytest.mark.asyncio
async def test_opened_user_fact_tightens_no_reason_and_retains_turn2_symptom(patched):
    _recent_facts(patched)
    # 签收第 2 天（48h 破损窗口刚过，仍在 7 天无理由窗口内）
    three_days_ago = (FIXED_NOW - timedelta(days=3)).isoformat(timespec="seconds")
    patched["facts"] = repo_facts(
        created_at=three_days_ago, delivered_at=three_days_ago,
        last_logistics_event_time=three_days_ago,
    )
    patched["decision"] = DiagnosisDecision(
        feedback="initial", chosen_step_ids=["troubleshoot_2"], proposed_action="none",
    )
    prep1 = await diagnosis_flow.prepare_diagnosis(make_state())
    dec1 = await diagnosis_flow.decide_diagnosis({**make_state(), **prep1})
    assert "quality_refund_form" in dec1["diagnostic_case"]["allowed_actions"]

    # 第二轮用户回复已拆封使用 → 必须写入 user_facts.opened=True、保留新症状，并剥离无理由退款入口
    turn2_text = "试了还是不行，已经拆封用了三天了"
    patched["decision"] = DiagnosisDecision(
        feedback="tried_failed", proposed_action="quality_refund_form", opened=True,
    )
    state2 = make_state(
        turn2_text,
        diagnostic_flow_status=dec1["diagnostic_flow_status"],
        diagnostic_case=dec1["diagnostic_case"],
        messages=[HumanMessage(FIRST_TEXT), HumanMessage(turn2_text)],
    )
    prep2 = await diagnosis_flow.prepare_diagnosis(state2)
    assert turn2_text in prep2["diagnostic_case"]["symptoms"]
    assert prep2["diagnostic_case"]["user_facts"].get("opened") is True

    dec2 = await diagnosis_flow.decide_diagnosis({**state2, **prep2})
    channels = dec2["diagnostic_case"]["snapshot"]["channels"]
    assert channels["no_reason_return_7d"]["status"] == "excluded_by_user_fact"
    # 拆封仅排除 7 天无理由，30 天质量问题退款窗口仍有效
    assert channels["quality_refund_30d"]["status"] == "eligible"
    assert "quality_refund_form" in dec2["diagnostic_case"]["allowed_actions"]