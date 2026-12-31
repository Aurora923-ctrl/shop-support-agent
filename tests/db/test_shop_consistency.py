"""交易域工程一致性测试:跨表恒等、数据自洽、退款幂等与越权回归。

与 test_shop_repository(单函数行为)不同,本文件守的是"跨表不变量"——
这些关系一旦被后续改动破坏,单函数测试未必发现,但真实业务已经对不上账。
"""
import pytest_asyncio
from sqlalchemy import text

from app.tools import business
from app.tools.builtin.orders import query_order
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


# ---------------- 金额恒等 ----------------

async def test_每张订单金额等于明细单价乘数量之和(seeded):
    async with seeded() as session:
        rows = (await session.execute(text("""
            SELECT o.order_id, o.total_amount,
                   COALESCE(SUM(i.unit_price * i.quantity), 0) AS calc
            FROM orders o
            LEFT JOIN order_items i ON i.order_id = o.order_id
            GROUP BY o.order_id, o.total_amount
        """))).all()
    assert len(rows) == 7                      # 种子里 7 张订单全部参与核对
    for _order_id, total, calc in rows:
        assert float(total) == float(calc)


async def test_明细单价和数量均为正(seeded):
    async with seeded() as session:
        bad = (await session.execute(text(
            "SELECT COUNT(*) FROM order_items WHERE unit_price <= 0 OR quantity <= 0"
        ))).scalar_one()
    assert bad == 0


async def test_商品价格与库存非负(seeded):
    async with seeded() as session:
        bad_price = (await session.execute(text(
            "SELECT COUNT(*) FROM products WHERE price < 0"))).scalar_one()
        bad_stock = (await session.execute(text(
            "SELECT COUNT(*) FROM inventory WHERE stock < 0"))).scalar_one()
    assert bad_price == 0 and bad_stock == 0


# ---------------- 数据自洽 ----------------

async def test_明细商品号在商品表都存在(seeded):
    async with seeded() as session:
        missing = (await session.execute(text("""
            SELECT COUNT(*) FROM order_items i
            LEFT JOIN products p ON p.product_id = i.product_id
            WHERE p.product_id IS NULL
        """))).scalar_one()
    assert missing == 0


async def test_订单物流单号都能查到事件(seeded):
    # 有 tracking_no 的订单,其单号在物流事件表至少有一条事件
    async with seeded() as session:
        orphan = (await session.execute(text("""
            SELECT COUNT(*) FROM orders o
            WHERE o.tracking_no IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM logistics_events e
                  WHERE e.tracking_no = o.tracking_no)
        """))).scalar_one()
    assert orphan == 0


async def test_无物流单号的订单不伪造轨迹(seeded):
    # 3002 待付款、4001 已付款,两单都还没发货,tracking_no 为 NULL 是真实
    # 业务状态而非数据缺失
    async with seeded() as session:
        null_count = (await session.execute(text(
            "SELECT COUNT(*) FROM orders WHERE tracking_no IS NULL"
        ))).scalar_one()
    assert null_count == 2


# ---------------- 越权回归 ----------------

async def test_查别人私有单被拒且不泄露字段(seeded):
    out = await query_order.ainvoke(
        {"order_id": "4001", "user_id": "u-alice"})
    assert out.get("code") == "order_not_owned"
    for field in ("amount", "product", "tracking_no", "status", "created_at"):
        assert field not in out


async def test_空身份查单一律拒绝(seeded):
    # 空身份(user_id 注入失败)不能当成"谁都行"。退款侧同逻辑由
    # business.owns_order 空身份返回 False,以及 test_agent_nodes 的拦截用例覆盖
    query = await query_order.ainvoke(
        {"order_id": "1001", "user_id": ""})
    assert query.get("code") == "order_not_owned"


async def test_演示单对任意身份可见但私有单隔离(seeded):
    assert await business.owns_order("u-陌生人", "1001") is True
    assert await business.owns_order("u-alice", "4001") is False
