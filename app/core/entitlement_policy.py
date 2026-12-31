"""售后通道权益快照（政策口径，非退款裁决）。

纯函数、零 IO、零模型调用。口径来源（policy_version = diagnosis-entitlement-v1）：
- data/kb/returns-policy.md：7 天无理由退货（自签收起）、48 小时破损补发（自签收起）、
  电子类商品保修 12 个月（自签收起）、换货 7 天；
- data/kb/product-faq.md：价格保护 7 天（自下单起算）；
- data/kb/after-sales-manual.md：电子类商品保修 12 个月，自签收日起算。

设计决策（见 docs/设计与计划/specs/2026-12-29-硬件故障售后联合诊断Spec.md）：
1. 7 天 / 48 小时按精确小时窗口计算（7×24h、48h），不做自然日取整；
2. 保修时长以商品字段 warranty_months 为第一优先级，KB 的“12 个月”是通用表述；
3. 任何必需事实缺失 fail-closed 成 unverified，绝不给 eligible；
4. 与 refund_policy.evaluate_quality_refund 口径分家：本模块只回答“有哪些渠道可走”，
   不裁决退款金额、是否通过或模拟善意政策。
"""
from __future__ import annotations

import calendar
from datetime import datetime

from app.core.refund_policy import POLICY as REFUND_POLICY

POLICY_VERSION = "diagnosis-entitlement-v1"

PRICE_PROTECTION_HOURS = 7 * 24
NO_REASON_RETURN_HOURS = 7 * 24
EXCHANGE_HOURS = 7 * 24
QUALITY_REFUND_HOURS = REFUND_POLICY.goodwill_days * 24
SHIPPING_DAMAGE_HOURS = 48
LOGISTICS_STALL_HOURS = 48

DOC_REFS = {
    "price_protection_7d": "product-faq.md#价格保护怎么申请",
    "shipping_damage_48h": "returns-policy.md#运输破损处理",
    "no_reason_return_7d": "returns-policy.md#无理由退货",
    "exchange_7d": "returns-policy.md#换货政策",
    "quality_refund_30d": "returns-policy.md#质量问题退换货",
    "warranty_repair_12m": "after-sales-manual.md#保修说明",
    "logistics_stalled": "after-sales-manual.md#常见问题处理时限",
}

CHANNEL_STATUSES = {
    "price_protection_7d": frozenset({"eligible", "expired", "unverified"}),
    "shipping_damage_48h": frozenset({"eligible", "expired", "not_delivered", "unverified"}),
    "no_reason_return_7d": frozenset({
        "eligible", "expired", "excluded_by_product_flag", "excluded_by_user_fact", "unverified",
    }),
    "exchange_7d": frozenset({"eligible", "expired", "unverified"}),
    "quality_refund_30d": frozenset({"eligible", "expired", "unverified"}),
    "warranty_repair_12m": frozenset({"in_warranty", "expired", "non_electronic", "unverified"}),
    "logistics_stalled": frozenset({"normal", "stalled_over_48h", "unknown"}),
}

ACTION_TYPES = frozenset({"none", "create_ticket", "quality_refund_form", "transfer_human"})
# 有任一正向售后渠道，才允许把“建售后工单”作为预填动作。
_POSITIVE_TICKET_CHANNELS = (
    ("shipping_damage_48h", "eligible"),
    ("no_reason_return_7d", "eligible"),
    ("exchange_7d", "eligible"),
    ("quality_refund_30d", "eligible"),
    ("price_protection_7d", "eligible"),
    ("warranty_repair_12m", "in_warranty"),
    ("logistics_stalled", "stalled_over_48h"),
)


def _parse_dt(value) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            return None
    return None


def add_months(dt: datetime, months: int) -> datetime:
    """按月加日期，月末按目标月最大天数截断（不引入额外依赖）。"""
    total = dt.month - 1 + months
    year = dt.year + total // 12
    month = total % 12 + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


def _hours_between(earlier: datetime, later: datetime) -> float:
    return (later - earlier).total_seconds() / 3600.0


def _channel(status: str, reason_code: str, name: str) -> dict:
    if status not in CHANNEL_STATUSES[name]:
        raise ValueError(f"invalid status {status} for {name}")
    return {"status": status, "reason_code": reason_code, "doc_ref": DOC_REFS[name]}


def compute_entitlement_snapshot(facts: dict, now: datetime,
                                 user_facts: dict | None = None) -> dict:
    """根据订单/商品事实与业务时钟，算出各售后渠道的资格快照。

    facts 字段（缺省一律视为不可验证，fail-closed）：
      order_id, order_status, created_at, delivered_at,
      product_id, product_name, warranty_months,
      is_custom, is_fresh, no_no_reason_return, policy_attributes_verified,
      last_logistics_event_time, last_logistics_status,
      item_unit_price, quantity, product_price
    user_facts 为用户补充的物理世界事实（如 opened=True 已拆封），只收紧不放开。
    """
    now = now.replace(tzinfo=None)
    user_facts = user_facts or {}
    created = _parse_dt(facts.get("created_at"))
    delivered = _parse_dt(facts.get("delivered_at"))
    last_move = _parse_dt(facts.get("last_logistics_event_time"))
    verified = facts.get("policy_attributes_verified") is True
    warranty_months = facts.get("warranty_months")

    hours_since_order = None
    if created is not None and now >= created:
        hours_since_order = _hours_between(created, now)
    hours_since_delivery = None
    if delivered is not None and now >= delivered:
        hours_since_delivery = _hours_between(delivered, now)
    hours_since_last_move = None
    if last_move is not None and now >= last_move:
        hours_since_last_move = _hours_between(last_move, now)

    channels: dict[str, dict] = {}

    # 价保：自下单起 7×24h 内（是否真的降价不在本快照裁决范围）
    if created is None or now < created:
        channels["price_protection_7d"] = _channel(
            "unverified", "missing_order_time", "price_protection_7d")
    elif hours_since_order <= PRICE_PROTECTION_HOURS:
        channels["price_protection_7d"] = _channel(
            "eligible", "within_order_window", "price_protection_7d")
    else:
        channels["price_protection_7d"] = _channel(
            "expired", "order_window_expired", "price_protection_7d")

    # 破损补发：自签收起 48 小时
    delivered_status = str(facts.get("order_status") or "")
    if delivered is None and delivered_status and delivered_status != "已签收":
        channels["shipping_damage_48h"] = _channel(
            "not_delivered", "not_delivered", "shipping_damage_48h")
    elif delivered is None or now < delivered:
        channels["shipping_damage_48h"] = _channel(
            "unverified", "missing_delivered_time", "shipping_damage_48h")
    elif hours_since_delivery <= SHIPPING_DAMAGE_HOURS:
        channels["shipping_damage_48h"] = _channel(
            "eligible", "within_delivery_window", "shipping_damage_48h")
    else:
        channels["shipping_damage_48h"] = _channel(
            "expired", "delivery_window_expired", "shipping_damage_48h")

    # 无理由退货：自签收起 7×24h，商品属性必须已核验且非定制/生鲜/不支持无理由
    if not verified:
        channels["no_reason_return_7d"] = _channel(
            "unverified", "product_unverified", "no_reason_return_7d")
    elif (facts.get("is_custom") is True or facts.get("is_fresh") is True
          or facts.get("no_no_reason_return") is True):
        channels["no_reason_return_7d"] = _channel(
            "excluded_by_product_flag", "product_flag_excluded", "no_reason_return_7d")
    elif user_facts.get("opened") is True:
        channels["no_reason_return_7d"] = _channel(
            "excluded_by_user_fact", "opened_excludes_no_reason_return", "no_reason_return_7d")
    elif delivered is None or now < delivered:
        channels["no_reason_return_7d"] = _channel(
            "unverified", "missing_delivered_time", "no_reason_return_7d")
    elif hours_since_delivery <= NO_REASON_RETURN_HOURS:
        channels["no_reason_return_7d"] = _channel(
            "eligible", "within_delivery_window", "no_reason_return_7d")
    else:
        channels["no_reason_return_7d"] = _channel(
            "expired", "delivery_window_expired", "no_reason_return_7d")

    # 换货：自签收起 7×24h
    if not verified:
        channels["exchange_7d"] = _channel("unverified", "product_unverified", "exchange_7d")
    elif delivered is None or now < delivered:
        channels["exchange_7d"] = _channel("unverified", "missing_delivered_time", "exchange_7d")
    elif hours_since_delivery <= EXCHANGE_HOURS:
        channels["exchange_7d"] = _channel("eligible", "within_delivery_window", "exchange_7d")
    else:
        channels["exchange_7d"] = _channel("expired", "delivery_window_expired", "exchange_7d")

    # 质量问题退款窗口：与 refund_policy.POLICY.goodwill_days（30 天）同源，拆封不影响质量故障退款
    if not verified:
        channels["quality_refund_30d"] = _channel(
            "unverified", "product_unverified", "quality_refund_30d")
    elif delivered is None or now < delivered:
        channels["quality_refund_30d"] = _channel(
            "unverified", "missing_delivered_time", "quality_refund_30d")
    elif hours_since_delivery <= QUALITY_REFUND_HOURS:
        channels["quality_refund_30d"] = _channel(
            "eligible", "within_quality_refund_window", "quality_refund_30d")
    else:
        channels["quality_refund_30d"] = _channel(
            "expired", "quality_refund_window_expired", "quality_refund_30d")

    # 保修：商品 warranty_months 个月，自签收起算；warranty_months<=0 视为非电子/无保修
    warranty_until = None
    if not verified:
        channels["warranty_repair_12m"] = _channel(
            "unverified", "product_unverified", "warranty_repair_12m")
    elif not isinstance(warranty_months, int) or warranty_months < 0:
        channels["warranty_repair_12m"] = _channel(
            "unverified", "missing_warranty_months", "warranty_repair_12m")
    elif warranty_months == 0:
        channels["warranty_repair_12m"] = _channel(
            "non_electronic", "warranty_not_applicable", "warranty_repair_12m")
    elif delivered is None or now < delivered:
        channels["warranty_repair_12m"] = _channel(
            "unverified", "missing_delivered_time", "warranty_repair_12m")
    else:
        warranty_until = add_months(delivered, warranty_months)
        if now <= warranty_until:
            channels["warranty_repair_12m"] = _channel(
                "in_warranty", "within_warranty_window", "warranty_repair_12m")
        else:
            channels["warranty_repair_12m"] = _channel(
                "expired", "warranty_expired", "warranty_repair_12m")

    # 物流停滞：最新物流事件超过 48 小时未更新（已签收不算停滞）
    last_status = str(facts.get("last_logistics_status") or "")
    if last_status == "DELIVERED":
        channels["logistics_stalled"] = _channel("normal", "delivered", "logistics_stalled")
    elif last_move is None or now < last_move:
        channels["logistics_stalled"] = _channel("unknown", "missing_event_time", "logistics_stalled")
    elif hours_since_last_move > LOGISTICS_STALL_HOURS:
        channels["logistics_stalled"] = _channel("stalled_over_48h", "no_update_over_48h",
                                                 "logistics_stalled")
    else:
        channels["logistics_stalled"] = _channel("normal", "recent_update", "logistics_stalled")

    return {
        "policy_version": POLICY_VERSION,
        "computed_at": now.isoformat(timespec="seconds"),
        "order_id": facts.get("order_id") or "",
        "product_id": facts.get("product_id") or "",
        "product_name": facts.get("product_name") or "",
        "facts_complete": bool(
            created is not None and delivered is not None and verified
            and isinstance(warranty_months, int) and not isinstance(warranty_months, bool)
            and facts.get("product_price") is not None
        ),
        "metrics": {
            "hours_since_order": (round(hours_since_order, 2)
                                  if hours_since_order is not None else None),
            "hours_since_delivery": (round(hours_since_delivery, 2)
                                     if hours_since_delivery is not None else None),
            "hours_since_last_logistics_move": (round(hours_since_last_move, 2)
                                                 if hours_since_last_move is not None else None),
            "warranty_until": warranty_until.date().isoformat() if warranty_until else None,
        },
        "channels": channels,
    }


def eligible_channels(snapshot: dict) -> list[str]:
    """正向渠道列表（eligible / in_warranty / stalled_over_48h）。"""
    result = []
    channels = snapshot.get("channels") or {}
    for name, status in _POSITIVE_TICKET_CHANNELS:
        if (channels.get(name) or {}).get("status") == status:
            result.append(name)
    return result


def allowed_actions(snapshot: dict, user_facts: dict | None = None, *,
                    refund_owned: bool = False) -> list[str]:
    """由快照生成允许提议的动作白名单；模型只能从中选。

    - quality_refund_form：仅当用户真实拥有该订单（写路径严格归属）且存在 7 天无理由/
      48 小时破损类可退资格时放行；用户补充的物理世界事实（如已拆封）会收紧无理由退货。
    - transfer_human：永远兜底。
    """
    user_facts = user_facts or {}
    channels = snapshot.get("channels") or {}
    no_reason = dict(channels.get("no_reason_return_7d") or {})
    if user_facts.get("opened") is True and no_reason.get("status") == "eligible":
        no_reason = {"status": "excluded_by_user_fact",
                     "reason_code": "opened_excludes_no_reason_return",
                     "doc_ref": no_reason.get("doc_ref", DOC_REFS["no_reason_return_7d"])}
    adjusted = {**channels, "no_reason_return_7d": no_reason} if no_reason else channels
    positive = []
    for name, status in _POSITIVE_TICKET_CHANNELS:
        if (adjusted.get(name) or {}).get("status") == status:
            positive.append(name)
    actions = []
    if positive:
        actions.append("create_ticket")
    if refund_owned and (
        "no_reason_return_7d" in positive
        or "shipping_damage_48h" in positive
        or "quality_refund_30d" in positive
    ):
        actions.append("quality_refund_form")
    actions.append("transfer_human")
    return actions


def gate_action(proposed_action: str | None, allowed: list[str]) -> dict:
    """门禁：模型提议只能落在白名单内，否则剥离成 none（二道防线，不是补丁）。"""
    proposed = proposed_action if isinstance(proposed_action, str) else "none"
    if proposed not in ACTION_TYPES:
        return {"action": "none", "stripped": True, "reason": "unknown_action"}
    if proposed == "none":
        return {"action": "none", "stripped": False, "reason": ""}
    if proposed in (allowed or []):
        return {"action": proposed, "stripped": False, "reason": ""}
    return {"action": "none", "stripped": True, "reason": "not_in_allowed_actions"}