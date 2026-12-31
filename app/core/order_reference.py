"""Shared order-reference extractor for refund and after-sales diagnosis flows."""
import re

_LABELED_ORDER_RE = re.compile(
    r"(?:订单(?:号)?|order\s*(?:id|no\.?))\s*[:：#]?\s*([A-Za-z0-9-]{4,32})",
    re.IGNORECASE,
)


def resolve_order_reference(raw: str, entities: dict | None, orders: list[dict]) -> str | None:
    """Resolve one explicit order reference from model entities, labeled IDs, or owned mentions."""
    text = raw or ""
    extracted = (entities or {}).get("order_id")
    if isinstance(extracted, str) and extracted and extracted in text:
        return extracted
    labeled = [m.group(1) for m in _LABELED_ORDER_RE.finditer(text)]
    if len(labeled) > 1:
        return "__ambiguous_order_reference__"
    if labeled:
        return labeled[0]
    mentioned = [o["order_id"] for o in orders if o["order_id"] in text]
    if len(mentioned) > 1:
        return "__ambiguous_order_reference__"
    return mentioned[0] if len(mentioned) == 1 else None
