"""订单数据源(真实 MySQL 仓储,纯 async)。

读写统一按持久化订单归属 orders.user_id == user_id 校验，不设演示单白名单后门。
"""
from app.db import shop_repository as shop


async def order_snapshot(order_id: str) -> dict:
    """订单完整快照(查真实库)。供 query_order 工具读取。"""
    return await shop.get_order_snapshot(order_id)


async def owns_order(user_id: str, order_id: str) -> bool:
    """订单归属唯一判据：空 user_id 一律拒绝，严格校验 orders.user_id == user_id。"""
    if not user_id or not order_id:
        return False
    return await shop.get_order_owner(order_id) == user_id


async def list_user_orders(user_id: str) -> list[dict]:
    """按 user_id 列出该用户名下本人订单(查真实库)。"""
    if not user_id:
        return []
    return await shop.list_orders_by_user(user_id)
