"""退款链路第 1 段：会话内只读准备（不创建、不修改任何案件）。

完整链路为三段式：本模块只读准备并产出 quality_refund_form 草稿 → 独立 API
（app/api/refund_cases.py）prepare/preview 核验资格并签发一次性授权令牌 → confirm 写入。
会话状态在 LangGraph checkpoint，案件状态在 refund_cases 等表，两者不共享存储。
"""
import unicodedata
import re

from langgraph.types import interrupt

from app.core import order_reference
from app.db import shop_repository
from app.graph import nodes

_REFUND_STATUS_TEXT = {
    "NONE": "当前订单没有查询到退款或退货申请。",
    "AUDITING": "退款申请正在审核或处理中。",
    "APPROVED": "退款申请已通过，正在等待后续处理。",
    "REJECTED": "退款申请未通过。",
    "REFUNDED": "退款已经完成。",
    "CANCELLED": "退款申请已经取消。",
    "PROCESSING": "退款请求已登记，平台结果尚未确认，请查看原案件并查询原退款请求。",
    "FAILED": "退款平台明确返回失败，本次退款未完成，请查看原案件或联系人工客服。",
    "RETURNING": "退货正在处理中。",
}

_CASE_STATUS_TEXT = {
    "draft": "退款申请尚未完成核验。",
    "facts_verified": "退款申请正在核验。",
    "awaiting_information": "退款申请正在等待补充信息，请打开原案件查看要求。",
    "awaiting_evidence": "退款申请正在等待您补充图片或视频凭证，请打开原案件上传。",
    "manual_review": "退款申请正在等待平台人工审核。",
    "awaiting_confirmation": "退款申请已核验，正在等待您最终确认；尚未发起退款。",
    "refund_submitting": _REFUND_STATUS_TEXT["PROCESSING"],
    "refund_pending": _REFUND_STATUS_TEXT["PROCESSING"],
    "refund_failed": _REFUND_STATUS_TEXT["FAILED"],
    "refunded": _REFUND_STATUS_TEXT["REFUNDED"],
    "rejected": _REFUND_STATUS_TEXT["REJECTED"],
    "cancelled": _REFUND_STATUS_TEXT["CANCELLED"],
}


def _cancelled(value):
    return isinstance(value, dict) and value.get("cancelled") is True


def _cancel_selection():
    return {"refund_selection_cancelled": True, "order_id": "", "order_data": {},
            "refund_items": [], "refund_item": {}, "refund_description": ""}

def _order_reference(state, orders):
    return order_reference.resolve_order_reference(
        nodes._user_text(state), state.get("entities") or {}, orders,
    )


async def select_refund_order(state):
    uid = state["user_id"]
    orders = await shop_repository.list_orders_by_user(uid)
    owned_order_ids = {o["order_id"] for o in orders}
    order_id = _order_reference(state, orders)

    if not orders:
        return {"order_id": "", "order_data": {"order_id": "", "items": [], "orders": []},
                "refund_items": [], "refund_item": {}, "refund_description": ""}

    if order_id not in owned_order_ids and order_id is None and len(orders) == 1:
        order_id = orders[0]["order_id"]
    while type(order_id) is not str or order_id not in owned_order_ids:
        order_id = interrupt({
            "type": "select_order", "orders": orders,
            "message": ("您提到的订单无法验证，请从本人订单中选择。"
                        if order_id is not None else "请选择要申请退款的订单。"),
        })
        if _cancelled(order_id):
            return _cancel_selection()
    items = await shop_repository.list_owned_order_items(uid, order_id)
    selected_order = next((o for o in orders if o["order_id"] == order_id), {})
    return {"order_id": order_id, "order_data": {
        "order_id": order_id, "order_status": selected_order.get("status", ""),
        "items": items, "orders": orders}, "refund_items": items}


async def select_refund_status_order(state):
    """Select an owned order for a read-only refund-status lookup."""
    uid = state["user_id"]
    orders = await shop_repository.list_orders_by_user(uid)
    owned_order_ids = {o["order_id"] for o in orders}
    if not orders:
        return {"order_id": ""}
    order_id = _order_reference(state, orders)
    if order_id is None and len(orders) == 1:
        order_id = orders[0]["order_id"]
    while type(order_id) is not str or order_id not in owned_order_ids:
        order_id = interrupt({"type": "select_order", "orders": orders})
        if _cancelled(order_id):
            return _cancel_selection()
    return {"order_id": order_id}


async def refund_status_reply(state):
    """Return persisted refund status without creating or mutating a case."""
    if state.get("refund_selection_cancelled"):
        return {"answer": "已取消本次退款查询，您可以继续提问。", "suggested_actions": []}
    if not state.get("order_id"):
        return {"answer": "没有找到您名下的订单，暂时无法查询退款进度。"}
    status = await shop_repository.get_refund_status(state.get("order_id", ""))
    cases = status.get("cases") or []
    if len(cases) > 1:
        raw = nodes._user_text(state)
        matches = [case for case in cases if case["case_id"] in raw]
        if not matches:
            matches = [case for case in cases
                       if case.get("product_name") and case["product_name"] in raw]
        selected = matches[0] if len(matches) == 1 else None
        while selected is None:
            value = interrupt({
                "type": "select_refund_case", "cases": cases,
                "message": "该订单有多宗退款申请，请选择要查询的商品和案件。",
            })
            if _cancelled(value):
                return {**_cancel_selection(), "answer": "已取消本次退款查询，您可以继续提问。",
                        "suggested_actions": []}
            case_id = value.get("refund_case_id") if isinstance(value, dict) else None
            selected = next((case for case in cases if case["case_id"] == case_id), None)
        status = {**status, **selected}
    code = status.get("return_code", "NONE")
    answer = _CASE_STATUS_TEXT.get(status.get("case_status")) or _REFUND_STATUS_TEXT.get(
        code, "暂时无法识别退款状态，请查看原案件或联系人工客服。")
    details = []
    if status.get("product_name"):
        details.append(f"商品：{status['product_name']}")
    if status.get("case_id"):
        details.append(f"退款案件：{status['case_id']}")
    if status.get("updated_at"):
        details.append(f"更新时间：{status['updated_at']}")
    if details:
        answer += " " + "；".join(details) + "。"
    return {
        "answer": answer,
        "trace": {"refund_status": code, "refund_status_scope": status.get("scope"),
                  "route": "refund_status_flow"},
    }


async def select_refund_item(state):
    if state.get("refund_selection_cancelled"):
        return {"refund_item": {}}
    items = state.get("refund_items") or []
    if not items:
        return {"refund_item": {}}
    if state.get("refund_item"):
        item_id = state["refund_item"].get("order_item_id")
        existing = next((i for i in items
                         if type(item_id) is int and i["order_item_id"] == item_id), None)
        if existing is not None:
            return {"refund_item": existing}

    raw = nodes._user_text(state)
    entities = state.get("entities") or {}
    quotes = entities.get("refund_product_mentions") or []
    quotes = [q.strip() for q in quotes if isinstance(q, str) and q.strip() and q.strip() in raw]
    if quotes:
        matched = []
        all_matched = True
        for quote in quotes:
            normalized = _normalize_match_text(quote)
            candidates = [item for item in items
                          if len(normalized) >= 2
                          and normalized in _normalize_match_text(item.get("product_name", ""))]
            if len(candidates) != 1:
                all_matched = False
            else:
                matched.append(candidates[0])
        unique = {item["order_item_id"]: item for item in matched}
        if all_matched and len(unique) == 1 and len(quotes) == 1:
            return {"refund_item": next(iter(unique.values()))}
    elif len(items) == 1:
        return {"refund_item": items[0]}

    item = None
    while item is None:
        value = interrupt({
            "type": "select_refund_item", "items": items,
            "message": ("无法在当前订单中唯一匹配您提到的商品，请选择订单明细。"
                        if quotes else "请选择要申请退款的商品。"),
        })
        if _cancelled(value):
            return _cancel_selection()
        item_id = value.get("order_item_id") if isinstance(value, dict) else None
        item = next((i for i in items
                     if type(item_id) is int and i["order_item_id"] == item_id), None)
    return {"refund_item": item}


def _normalize_match_text(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def _refund_issue_quote(state) -> str:
    quote = (state.get("entities") or {}).get("refund_issue_quote")
    raw = nodes._user_text(state)
    if not isinstance(quote, str):
        return ""
    quote = quote.strip()
    normalized = _normalize_match_text(quote)
    generic = {"质量问题", "商品有问题", "有质量问题", "商品坏了", "不好用", "我要退款",
               "申请退款", "申请质量问题退款", "退款"}
    if (not quote or len(quote) > 1000 or quote not in raw
            or normalized in generic or len(normalized) < 2):
        return ""
    mentions = (state.get("entities") or {}).get("refund_product_mentions") or []
    mentions = [m.strip() for m in mentions
                if isinstance(m, str) and m.strip() and m.strip() in raw]
    item = state.get("refund_item") or {}
    if mentions:
        matched_ids = set()
        for mention in mentions:
            key = _normalize_match_text(mention)
            matches = [candidate for candidate in state.get("refund_items", [])
                       if len(key) >= 2
                       and key in _normalize_match_text(candidate.get("product_name", ""))]
            if len(matches) != 1:
                return ""
            matched_ids.add(matches[0].get("order_item_id"))
        if matched_ids != {item.get("order_item_id")}:
            return ""
    return quote


async def collect_refund_description(state):
    if state.get("refund_selection_cancelled"):
        return {"refund_description": ""}
    item = state.get("refund_item") or {}
    if not item:
        return {"refund_description": ""}
    existing = state.get("refund_description")
    if isinstance(existing, str) and 4 <= len(existing.strip()) <= 1000:
        return {"refund_description": existing.strip()}
    quote = _refund_issue_quote(state)
    if quote:
        return {"refund_description": quote}
    if (state.get("order_data") or {}).get("order_status") == "已付款":
        return {"refund_description": "订单尚未发货，申请仅退款"}
    description = ""
    while not 4 <= len(description) <= 1000:
        value = interrupt({"type": "describe_refund_issue", "item": item, "prefill": quote})
        if _cancelled(value):
            return _cancel_selection()
        description = (
            value.get("refund_description", "").strip()
            if isinstance(value, dict) else ""
        )
    return {"refund_description": description}


async def refund_reply(state):
    if state.get("refund_selection_cancelled"):
        return {"answer": "已退出本次退款申请准备，未创建退款案件。您可以继续提问。",
                "suggested_actions": []}
    item = state.get("refund_item")
    if not item:
        message = ("没有找到您名下可用于申请退款的订单，请核对订单或联系人工客服。"
                   if not state.get("order_id") else "订单暂无可处理的商品明细，请联系人工核实。")
        return {"answer": message,
                "suggested_actions": [{"type": "transfer_human"}]}
    order_status = (state.get("order_data") or {}).get("order_status", "")
    is_unshipped = order_status == "已付款"
    reason_code = "unshipped_refund" if is_unshipped else "quality_issue"
    if is_unshipped:
        answer = ("您的订单尚未发货，已为您准备未发货仅退款申请（无需上传质量故障凭证）。"
                  "提交后系统将核验实付金额，符合自动额度可直接确认退款；超出自动额度将进入"
                  "平台审核。当前为模拟退款，不会发生真实资金变动。")
    else:
        answer = ("已根据所选商品和您填写的质量问题准备退款申请。创建申请后，系统会"
                  "核验订单、签收、金额和凭证，再请您确认退款。若资料需要进一步核验，"
                  "退款申请会进入平台审核，审核结果会更新在本案件中；如需客服继续沟通，"
                  "您可以另外选择转人工客服。当前为模拟退款，不会发生真实资金变动。")
    return {
        "answer": answer,
        "suggested_actions": [{
            "type": "quality_refund_form", "draft": {
                **item, "order_id": state["order_id"],
                "conversation_id": state["conversation_id"],
                "reason_code": reason_code,
                "description": state.get("refund_description", ""),
                "item_options": list(state.get("refund_items") or []),
                "order_options": list((state.get("order_data") or {}).get("orders") or [])}}],
    }
