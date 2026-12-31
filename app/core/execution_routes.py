"""Canonical, model-visible conversation routes.

Each value identifies the intended graph path. Shared graph nodes may have
several route values when downstream behavior still needs that distinction
(for example, order vs logistics lookup, or recommendation vs add-to-cart).
"""
from typing import Literal

ExecutionRoute = Literal[
    "order_status_lookup", "logistics_status_lookup", "ticket_status_lookup",
    "create_ticket", "transfer_human", "complaint", "refund_status_lookup",
    "policy_search", "refund_application_prepare", "after_sales_status_lookup",
    "repair_or_warranty", "add_to_cart", "product_knowledge",
    "product_recommendation", "multi_intent_dispatch",
    "business_fallback", "chitchat", "clarify",
]

VALID_EXECUTION_ROUTES = frozenset(ExecutionRoute.__args__)
