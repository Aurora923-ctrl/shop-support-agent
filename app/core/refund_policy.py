"""Merchant demo policy, not a statement of statutory refund entitlements."""
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Decimal


@dataclass(frozen=True)
class QualityRefundPolicy:
    version: str = "demo-quality-goodwill-v1"
    automatic_limit: str = "100.00"
    goodwill_days: int = 30

    def to_dict(self) -> dict:
        return asdict(self)


POLICY = QualityRefundPolicy()


def evaluate_quality_refund(facts: dict, policy: QualityRefundPolicy = POLICY) -> dict:
    """Replay uses a persisted clock, exact decimal strings and frozen policy."""
    def result(decision, code, evidence=()):
        return {
            "decision": decision, "reason_code": code,
            "policy_version": policy.version, "matched_rules": [code],
            "required_evidence": list(evidence),
            "approved_amount": facts["claimed_amount"] if decision == "eligible" else None,
        }

    reason_code = facts.get("reason_code") or "quality_issue"
    if reason_code == "unshipped_refund":
        if facts["order_status"] != "已付款" or facts.get("delivered_at"):
            return result("manual_review", "order_not_unshipped")
        if not facts["amount_verified"]:
            return result("manual_review", "paid_amount_unverified")
        claimed = Decimal(facts["claimed_amount"])
        if claimed <= 0 or claimed > Decimal(facts["item_payable_amount"]):
            return result("ineligible", "amount_invalid")
        if claimed > Decimal(policy.automatic_limit):
            return result("manual_review", "outside_demo_goodwill")
        return result("eligible", "unshipped_auto_refund")

    if facts["order_status"] != "已签收" or not facts["delivered_at"]:
        return result("manual_review", "delivery_unverified")
    now = datetime.fromisoformat(facts["evaluated_at"])
    delivered = datetime.fromisoformat(facts["delivered_at"])
    if now < delivered:
        return result("manual_review", "delivery_time_invalid")
    if not facts["amount_verified"]:
        return result("manual_review", "paid_amount_unverified")
    claimed = Decimal(facts["claimed_amount"])
    if claimed <= 0 or claimed > Decimal(facts["item_payable_amount"]):
        return result("ineligible", "amount_invalid")
    if len(facts["description"].strip()) < 4:
        return result("needs_information", "description_required")
    if not facts["evidence"]:
        return result("evidence_required", "evidence_required", ("photo_or_video",))
    # A file proves neither a defect nor entitlement. This is limited demo goodwill.
    if (claimed > Decimal(policy.automatic_limit)
            or now > delivered + timedelta(days=policy.goodwill_days)):
        return result("manual_review", "outside_demo_goodwill")
    if not facts["product_metadata_verified"]:
        return result("manual_review", "product_unverified")
    flags = facts.get("product_flags") or {}
    if flags.get("is_custom"):
        return result("manual_review", "custom_product_review")
    if flags.get("is_fresh"):
        return result("manual_review", "fresh_product_review")
    # no_no_reason_return only affects no-reason returns; it is not a quality-refund veto.
    return result("eligible", "demo_low_value_goodwill")
