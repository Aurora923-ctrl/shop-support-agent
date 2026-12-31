"""售后联合诊断的只读事实读取（服务端确定性，不注册为模型可调工具）。

与 shop_repository.get_order_snapshot 的差别：这里返回原始时间戳、全部订单项、
商品政策属性（is_custom/is_fresh/no_no_reason_return/warranty_months/
policy_attributes_verified）以及 logistics_events 的 DELIVERED 事件时间，
供 entitlement_policy.compute_entitlement_snapshot 做确定性计算。
不扩改 get_order_snapshot，避免动到 query_order 工具的既有输出格式与测试。
"""
from __future__ import annotations

import app.db.base as db
from app.db.models import LogisticsEvent, Order, OrderItem, Product
from sqlalchemy import select


def _iso(value) -> str | None:
    return value.isoformat(timespec="seconds") if value is not None else None


async def get_order_diagnosis_facts(order_id: str) -> dict | None:
    """读取一笔订单的诊断事实；订单/明细不存在返回 None（调用点按 failed 处理）。"""
    if not order_id:
        return None
    async with db.async_session() as session:
        order = await session.get(Order, order_id)
        if order is None:
            return None
        item_rows = list((await session.scalars(
            select(OrderItem).where(OrderItem.order_id == order_id).order_by(OrderItem.id)
        )).all())
        if not item_rows:
            return None
        items: list[dict] = []
        for row in item_rows:
            product = await session.get(Product, row.product_id)
            items.append({
                "order_item_id": row.id,
                "product_id": row.product_id,
                "product_name": row.product_name_snapshot,
                "quantity": row.quantity,
                "unit_price": float(row.unit_price),
                "line_amount": str(row.unit_price * row.quantity),
                "product_price": float(product.price) if product is not None else None,
                "warranty_months": int(product.warranty_months) if product is not None else None,
                "is_custom": bool(product.is_custom) if product is not None else False,
                "is_fresh": bool(product.is_fresh) if product is not None else False,
                "no_no_reason_return": (
                    bool(product.no_no_reason_return) if product is not None else False),
                "policy_attributes_verified": (
                    bool(product.policy_attributes_verified) if product is not None else False),
            })
        events = list((await session.scalars(
            select(LogisticsEvent)
            .where(LogisticsEvent.tracking_no == order.tracking_no)
            .order_by(LogisticsEvent.seq)
        )).all()) if order.tracking_no else []
        delivered_times = [e.event_time for e in events
                           if e.status_code == "DELIVERED" and e.event_time is not None]
        delivered_at = min(delivered_times) if delivered_times else None
        last_event = events[-1] if events else None
        return {
            "order_id": order.order_id,
            "user_id": order.user_id,
            "order_status": order.status,
            "total_amount": str(order.total_amount),
            "tracking_no": order.tracking_no,
            "created_at": _iso(order.created_at),
            "delivered_at": _iso(delivered_at),
            "last_logistics_event_time": _iso(last_event.event_time) if last_event else None,
            "last_logistics_status": last_event.status_code if last_event else None,
            "logistics_trace": [e.event_desc for e in events[-5:]],
            "items": items,
        }