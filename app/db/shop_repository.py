"""电商交易域仓储层:订单/商品/库存/物流/保修/退款统一从这里查真实 MySQL。

与 repository.py 分文件存放,避免单文件持续膨胀。session 经 app.db.base 模块属性
访问,测试 monkeypatch ``app.db.base.async_session`` 即可切到测试库。
返回 dict 的字段与原 mock 工具输出对齐,工具层只做薄转换;Decimal 与 datetime
在此统一转成可 JSON 序列化的 float 与字符串。
"""
from datetime import datetime

from dateutil.relativedelta import relativedelta
from sqlalchemy import func, select

import app.db.base as db
from app.core.refund_clock import business_now
from app.db.models import (
    Inventory,
    LogisticsEvent,
    Order,
    OrderItem,
    Product,
    RefundCase,
)

_REFUND_CASE_RETURN_CODE = {
    "draft": "AUDITING",
    "facts_verified": "AUDITING",
    "awaiting_information": "AUDITING",
    "awaiting_evidence": "AUDITING",
    "manual_review": "AUDITING",
    "awaiting_confirmation": "AUDITING",
    "refund_submitting": "PROCESSING",
    "refund_pending": "PROCESSING",
    "refunded": "REFUNDED",
    "refund_failed": "FAILED",
    "rejected": "REJECTED",
    "cancelled": "CANCELLED",
}


def _fmt_dt(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M")


# ---------------- 商品与库存 ----------------

async def find_product(keyword: str) -> dict | None:
    """按名称模糊查询商品(含库存),取 product_id 最小的一条;无匹配返回 None。"""
    async with db.async_session() as s:
        row = (await s.execute(
            select(Product, Inventory)
            .join(Inventory, Inventory.product_id == Product.product_id)
            .where(Product.name.like(f"%{keyword}%"))
            .order_by(Product.product_id)
            .limit(1)
        )).first()
        if row is None:
            return None
        product, inventory = row
        return {
            "product_name": product.name,
            "price": float(product.price),
            "stock": inventory.stock,
            "spec": product.spec,
        }


def _product_row(product: Product, inventory: Inventory | None) -> dict:
    """商品 + 库存 → 导购候选 dict（Decimal 统一转 float，字段缺失不臆造）。"""
    return {
        "product_id": product.product_id,
        "product_name": product.name,
        "spec": product.spec,
        "price": float(product.price),
        "warranty_months": product.warranty_months,
        "stock": inventory.stock if inventory is not None else 0,
    }


async def get_products_by_ids(product_ids: list[str]) -> list[dict]:
    """按商品号批量回查（点名对比 / provenance 事实回查）；返回顺序按入参对齐，缺失 id 不补造。"""
    ids = [pid for pid in dict.fromkeys(product_ids) if pid]
    if not ids:
        return []
    async with db.async_session() as s:
        rows = (await s.execute(
            select(Product, Inventory)
            .join(Inventory, Inventory.product_id == Product.product_id, isouter=True)
            .where(Product.product_id.in_(ids))
        )).all()
        by_id = {product.product_id: _product_row(product, inventory)
                 for product, inventory in rows}
        return [by_id[pid] for pid in ids if pid in by_id]


# ---------------- 订单 ----------------

async def get_order_owner(order_id: str) -> str | None:
    """订单归属用户 id;订单不存在返回 None。"""
    async with db.async_session() as s:
        order = await s.get(Order, order_id)
        return order.user_id if order else None


async def list_orders_by_user(user_id: str) -> list[dict]:
    """该用户名下订单简要列表(按下单时间倒序),商品名取明细第一行。"""
    async with db.async_session() as s:
        orders = list((await s.execute(
            select(Order)
            .where(Order.user_id == user_id)
            .order_by(Order.created_at.desc())
        )).scalars())
        result = []
        for order in orders:
            item = (await s.execute(
                select(OrderItem)
                .where(OrderItem.order_id == order.order_id)
                .order_by(OrderItem.id)
                .limit(1)
            )).scalar_one_or_none()
            result.append({
                "order_id": order.order_id,
                "product": item.product_name_snapshot if item else "",
                "status": order.status,
                "amount": float(order.total_amount),
            })
        return result


async def get_order_snapshot(order_id: str) -> dict | None:
    """订单完整快照,字段对齐原 mock order_snapshot;订单不存在返回 None。"""
    async with db.async_session() as s:
        order = await s.get(Order, order_id)
        if order is None:
            return None
        item = (await s.execute(
            select(OrderItem)
            .where(OrderItem.order_id == order_id)
            .order_by(OrderItem.id)
            .limit(1)
        )).scalar_one_or_none()
        return {
            "order_id": order.order_id,
            "status": order.status,
            "amount": float(order.total_amount),
            "created_at": _fmt_dt(order.created_at),
            "product": item.product_name_snapshot if item else "",
            "tracking_no": order.tracking_no,
        }


async def list_owned_order_items(user_id: str, order_id: str) -> list[dict]:
    async with db.async_session() as s:
        rows = (await s.execute(select(OrderItem).join(
            Order, Order.order_id == OrderItem.order_id).where(
                Order.user_id == user_id, Order.order_id == order_id
            ).order_by(OrderItem.id))).scalars()
        return [{"order_item_id": item.id, "product_name": item.product_name_snapshot,
                 "quantity": item.quantity,
                 "line_amount": str(item.unit_price * item.quantity)} for item in rows]


# ---------------- 物流 ----------------

async def get_logistics(tracking_no: str) -> dict | None:
    """物流轨迹:最后一个事件给状态码与城市,全部事件描述组成 trace;无事件返回 None。"""
    async with db.async_session() as s:
        events = list((await s.execute(
            select(LogisticsEvent)
            .where(LogisticsEvent.tracking_no == tracking_no)
            .order_by(LogisticsEvent.seq)
        )).scalars())
        if not events:
            return None
        last = events[-1]
        return {
            "tracking_no": tracking_no,
            "status_code": last.status_code,
            "current_city": last.city,
            "trace": [event.event_desc for event in events],
        }


# ---------------- 保修 ----------------

async def get_warranty(order_id: str) -> dict | None:
    """保修状态：到期日 = 签收事件时间 + 商品保修月数（缺签收事件时退化为下单时间），
    与业务时钟 business_now() 比较得出在保/过保（KB：电子类商品自签收起保修）。"""
    async with db.async_session() as s:
        order = await s.get(Order, order_id)
        if order is None:
            return None
        item = (await s.execute(
            select(OrderItem)
            .where(OrderItem.order_id == order_id)
            .order_by(OrderItem.id)
            .limit(1)
        )).scalar_one_or_none()
        if item is None:
            return None
        product = await s.get(Product, item.product_id)
        delivered = await s.scalar(
            select(func.min(LogisticsEvent.event_time)).where(
                LogisticsEvent.tracking_no == order.tracking_no,
                LogisticsEvent.status_code == "DELIVERED",
            )
        ) if order.tracking_no else None
        start = delivered or order.created_at
        warranty_until = start + relativedelta(months=product.warranty_months)
        code = "IN_WARRANTY" if warranty_until > business_now() else "EXPIRED"
        return {
            "order_id": order_id,
            "warranty_code": code,
            "warranty_until": warranty_until.strftime("%Y-%m-%d"),
        }


# ---------------- 退款 ----------------

async def get_refund_status(order_id: str) -> dict:
    """Expose every case for the order; callers must disambiguate multiple cases."""
    async with db.async_session() as s:
        rows = (await s.execute(
            select(RefundCase, OrderItem.product_name_snapshot)
            .join(OrderItem, RefundCase.order_item_id == OrderItem.id)
            .where(RefundCase.order_id == order_id)
            .order_by(RefundCase.updated_at.desc(), RefundCase.created_at.desc())
        )).all()
        if rows:
            cases = [{
                "order_id": order_id,
                "return_code": _REFUND_CASE_RETURN_CODE.get(case.status, "AUDITING"),
                "updated_at": _fmt_dt(case.updated_at),
                "scope": "item",
                "case_id": case.case_id,
                "order_item_id": case.order_item_id,
                "product_name": product_name,
                "case_status": case.status,
            } for case, product_name in rows]
            if len(cases) == 1:
                return cases[0]
            return {"order_id": order_id, "return_code": "MULTIPLE", "scope": "items",
                    "updated_at": cases[0]["updated_at"], "cases": cases}
        return {"order_id": order_id, "return_code": "NONE",
                "updated_at": None, "scope": None}
