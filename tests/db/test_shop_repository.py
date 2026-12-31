"""电商交易域仓储层单测:灌入种子 SQL 后逐函数验证真实查询。"""
import pytest_asyncio
from sqlalchemy import text

from app.db import shop_repository as shop
from scripts.seed_ecommerce import _SEED_SQL, _split_sql


async def _insert_seed(factory) -> None:
    stmts = [s.strip() for s in _split_sql(
        _SEED_SQL.read_text(encoding="utf-8")) if s.strip()]
    async with factory() as session:
        for stmt in stmts:
            await session.execute(text(stmt))
        await session.commit()


@pytest_asyncio.fixture
async def seeded(db_session_factory):
    await _insert_seed(db_session_factory)
    return db_session_factory


# ---------------- 商品与库存 ----------------

async def test_模糊查询命中最小商品号(seeded):
    out = await shop.find_product("猫砂")
    assert out == {"product_name": "智能猫砂盆", "price": 899.0,
                   "stock": 120, "spec": "标准装"}


async def test_无匹配返回_None(seeded):
    assert await shop.find_product("根本不存在的东西") is None


async def test_零库存记录在库存表中可查(seeded):
    # P1004 与 P1003 同名"猫粮",模糊查询只返回 product_id 最小的 P1003;
    # 零库存的 P1004 直接在库存表验证
    out = await shop.find_product("猫粮")
    assert out["product_name"] == "猫粮" and out["stock"] == 300
    async with seeded() as session:
        stock = (await session.execute(text(
            "SELECT stock FROM inventory WHERE product_id='P1004'"
        ))).scalar_one()
    assert stock == 0


# ---------------- 订单 ----------------

async def test_查询订单归属(seeded):
    assert await shop.get_order_owner("3001") == "u-alice"
    assert await shop.get_order_owner("4001") == "u-bob"
    assert await shop.get_order_owner("8888") is None


async def test_列出用户名下订单(seeded):
    alice = await shop.list_orders_by_user("u-alice")
    assert {o["order_id"] for o in alice} == {"1001", "2002", "3001", "3002"}
    assert all({"order_id", "product", "status", "amount"} <= set(o)
               for o in alice)
    bob = await shop.list_orders_by_user("u-bob")
    assert len(bob) == 2


async def test_订单快照字段完整(seeded):
    out = await shop.get_order_snapshot("1001")
    assert out["order_id"] == "1001" and out["status"] == "已签收"
    assert out["amount"] == 899.0 and out["product"] == "智能猫砂盆"
    assert out["tracking_no"] == "SF1001000001"
    assert out["created_at"] == "2026-07-01 10:00"
    assert await shop.get_order_snapshot("8888") is None


# ---------------- 物流 ----------------

async def test_物流轨迹取最后事件(seeded):
    out = await shop.get_logistics("SF1001000001")
    assert out["status_code"] == "DELIVERED"
    assert out["current_city"] == "上海"
    assert len(out["trace"]) == 4
    assert await shop.get_logistics("SF-NOPE") is None


# ---------------- 保修 ----------------

async def test_保修按保修月数计算(seeded):
    in_warranty = await shop.get_warranty("1001")
    assert in_warranty["warranty_code"] == "IN_WARRANTY"
    expired = await shop.get_warranty("3002")  # P1008 保修 0 月
    assert expired["warranty_code"] == "EXPIRED"


# ---------------- 退款 ----------------

async def test_退货进度状态映射(seeded):
    # 退款状态只来自退款案件；商品订单种子不再伪造一份平行退款记录。
    assert (await shop.get_refund_status("5001"))["return_code"] == "NONE"
    assert (await shop.get_refund_status("3002"))["return_code"] == "NONE"
    none = await shop.get_refund_status("1001")
    assert none["return_code"] == "NONE" and none["updated_at"] is None
