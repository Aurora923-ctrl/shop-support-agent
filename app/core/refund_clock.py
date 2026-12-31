"""Business-local clock used by deterministic refund facts."""
from datetime import datetime
from zoneinfo import ZoneInfo


BUSINESS_TIMEZONE = ZoneInfo("Asia/Shanghai")


def business_now() -> datetime:
    """Return the naive business-local time stored in MySQL DATETIME columns."""
    return datetime.now(BUSINESS_TIMEZONE).replace(tzinfo=None)
