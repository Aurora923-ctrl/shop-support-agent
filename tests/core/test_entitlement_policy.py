"""权益快照纯函数：边界、fail-closed、门禁白名单与 KB 常量同步。"""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.core import diagnosis_playbook, entitlement_policy as ep

REPO = Path(__file__).resolve().parents[2]
KB = REPO / "data" / "kb"


def make_facts(**overrides):
    facts = {
        "order_id": "1001",
        "order_status": "已签收",
        "created_at": "2026-07-01T10:00:00",
        "delivered_at": "2026-07-03T15:00:00",
        "product_id": "P1001",
        "product_name": "智能猫砂盆",
        "warranty_months": 12,
        "is_custom": False,
        "is_fresh": False,
        "no_no_reason_return": False,
        "policy_attributes_verified": True,
        "last_logistics_event_time": "2026-07-03T15:00:00",
        "last_logistics_status": "DELIVERED",
        "item_unit_price": 899.0,
        "quantity": 1,
        "product_price": 899.0,
    }
    facts.update(overrides)
    return facts


def snapshot(facts=None, now=None, user_facts=None):
    return ep.compute_entitlement_snapshot(
        facts or make_facts(), now or datetime(2026, 12, 29, 12, 0, 0), user_facts)


def test_in_warranty_from_delivered_time_and_12_month_product_field():
    snap = snapshot()
    assert snap["policy_version"] == ep.POLICY_VERSION
    channel = snap["channels"]["warranty_repair_12m"]
    assert channel["status"] == "in_warranty"
    assert snap["metrics"]["warranty_until"] == "2027-07-03"


def test_warranty_boundary_plus_minus_one_second():
    delivered = datetime(2026, 7, 3, 15, 0, 0)
    until = ep.add_months(delivered, 12)
    assert snapshot(now=until)["channels"]["warranty_repair_12m"]["status"] == "in_warranty"
    assert snapshot(now=until + timedelta(seconds=1))["channels"]["warranty_repair_12m"][
        "status"] == "expired"


def test_seven_day_no_reason_window_exact_hours():
    delivered = datetime(2026, 12, 20, 10, 0, 0)
    facts = make_facts(delivered_at=delivered.isoformat(timespec="seconds"),
                       created_at="2026-12-19T09:00:00",
                       last_logistics_event_time=delivered.isoformat(timespec="seconds"))
    assert snapshot(facts, now=delivered + timedelta(hours=168))["channels"][
        "no_reason_return_7d"]["status"] == "eligible"
    assert snapshot(facts, now=delivered + timedelta(hours=168, seconds=1))["channels"][
        "no_reason_return_7d"]["status"] == "expired"


def test_48h_shipping_damage_window():
    delivered = datetime(2026, 12, 27, 10, 0, 0)
    facts = make_facts(delivered_at=delivered.isoformat(timespec="seconds"))
    assert snapshot(facts, now=delivered + timedelta(hours=48))["channels"][
        "shipping_damage_48h"]["status"] == "eligible"
    assert snapshot(facts, now=delivered + timedelta(hours=48, seconds=1))["channels"][
        "shipping_damage_48h"]["status"] == "expired"


def test_price_protection_counts_from_created_at_not_delivery():
    created = datetime(2026, 12, 20, 9, 0, 0)
    delivered = datetime(2026, 12, 25, 9, 0, 0)
    facts = make_facts(created_at=created.isoformat(timespec="seconds"),
                       delivered_at=delivered.isoformat(timespec="seconds"))
    # 下单第 8 天：价保过期，但签收第 3 天无理由仍在窗口
    snap = snapshot(facts, now=created + timedelta(days=8))
    assert snap["channels"]["price_protection_7d"]["status"] == "expired"
    assert snap["channels"]["no_reason_return_7d"]["status"] == "eligible"


def test_missing_delivered_fails_closed_unverified():
    snap = snapshot(make_facts(delivered_at=None))
    assert snap["channels"]["no_reason_return_7d"]["status"] == "unverified"
    assert snap["channels"]["exchange_7d"]["status"] == "unverified"
    assert snap["channels"]["warranty_repair_12m"]["status"] == "unverified"
    assert snap["channels"]["shipping_damage_48h"]["status"] == "unverified"
    assert snap["facts_complete"] is False


def test_unverified_product_never_eligible():
    snap = snapshot(make_facts(policy_attributes_verified=False))
    for name in ("no_reason_return_7d", "exchange_7d", "warranty_repair_12m"):
        assert snap["channels"][name]["status"] == "unverified"


def test_product_flags_exclude_no_reason():
    for flag in ("is_custom", "is_fresh", "no_no_reason_return"):
        snap = snapshot(make_facts(**{flag: True}))
        assert snap["channels"]["no_reason_return_7d"]["status"] == "excluded_by_product_flag"


def test_user_fact_opened_excludes_no_reason_return():
    facts = make_facts(delivered_at="2026-12-27T10:00:00",
                       last_logistics_event_time="2026-12-27T10:00:00")
    now = datetime(2026, 12, 29, 12, 0, 0)
    assert snapshot(facts, now)["channels"]["no_reason_return_7d"]["status"] == "eligible"
    assert snapshot(facts, now, {"opened": True})["channels"][
        "no_reason_return_7d"]["status"] == "excluded_by_user_fact"


def test_warranty_zero_months_is_non_electronic():
    snap = snapshot(make_facts(warranty_months=0))
    assert snap["channels"]["warranty_repair_12m"]["status"] == "non_electronic"


def test_logistics_stalled_over_48h():
    last = datetime(2026, 12, 29, 12, 0, 0) - timedelta(hours=49)
    facts = make_facts(last_logistics_event_time=last.isoformat(timespec="seconds"),
                       last_logistics_status="IN_TRANSIT", order_status="已发货",
                       delivered_at=None)
    assert snapshot(facts)["channels"]["logistics_stalled"]["status"] == "stalled_over_48h"
    recent = make_facts(last_logistics_event_time=(datetime(2026, 12, 29, 12, 0, 0)
                                                   - timedelta(hours=10)).isoformat(timespec="seconds"),
                        last_logistics_status="IN_TRANSIT", order_status="已发货",
                        delivered_at=None)
    assert snapshot(recent)["channels"]["logistics_stalled"]["status"] == "normal"


def test_add_months_clamps_month_end():
    assert ep.add_months(datetime(2026, 1, 31, 8, 0, 0), 1) == datetime(2026, 2, 28, 8, 0, 0)
    assert ep.add_months(datetime(2024, 1, 31, 8, 0, 0), 1) == datetime(2024, 2, 29, 8, 0, 0)


def test_allowed_actions_and_gate():
    snap = snapshot()  # 在保、其他窗口均过期
    allowed = ep.allowed_actions(snap, refund_owned=True)
    assert "create_ticket" in allowed and "transfer_human" in allowed
    assert "quality_refund_form" not in allowed  # 签收已超 7 天
    assert ep.gate_action("quality_refund_form", allowed) == {
        "action": "none", "stripped": True, "reason": "not_in_allowed_actions"}
    assert ep.gate_action("create_ticket", allowed)["action"] == "create_ticket"
    assert ep.gate_action("drop_table", allowed)["reason"] == "unknown_action"


def test_quality_refund_form_requires_owned_order_and_window():
    delivered = datetime(2026, 12, 27, 10, 0, 0)
    facts = make_facts(delivered_at=delivered.isoformat(timespec="seconds"),
                       last_logistics_event_time=delivered.isoformat(timespec="seconds"))
    snap = snapshot(facts, now=datetime(2026, 12, 29, 12, 0, 0))
    assert "quality_refund_form" in ep.allowed_actions(snap, refund_owned=True)
    assert "quality_refund_form" not in ep.allowed_actions(snap, refund_owned=False)


def test_playbook_parses_kb_troubleshooting_and_syncs_constants():
    steps = diagnosis_playbook.lookup_steps("智能猫砂盆")
    assert len(steps) == 1
    assert "废砂盒" in steps[0]["text"] and steps[0]["source_ref"].endswith("#常见故障自查")
    assert len(diagnosis_playbook.all_steps()) == 4
    assert diagnosis_playbook.lookup_steps("不存在的东西") == []

    returns = (KB / "returns-policy.md").read_text(encoding="utf-8")
    faq = (KB / "product-faq.md").read_text(encoding="utf-8")
    manual = (KB / "after-sales-manual.md").read_text(encoding="utf-8")
    assert "7 天" in returns and "48 小时" in returns and "12 个月" in returns
    assert "7 天" in faq
    assert "12 个月" in manual and "自签收日起算" in manual
    # 代码常量与文档口径一致（防双源漂移）
    assert ep.NO_REASON_RETURN_HOURS == 7 * 24 and ep.SHIPPING_DAMAGE_HOURS == 48
    assert ep.PRICE_PROTECTION_HOURS == 7 * 24
    for ref in ep.DOC_REFS.values():
        assert (KB / ref.split("#")[0]).exists()