"""订单归属校验:工具只认「这一单是不是这个人的」,不认模型说了什么。

为什么要有这组测试:query_order 早先只收 order_id,报个号就把单查出来念给用户听,
这是最经典的越权访问(IDOR)。身份不能让模型填——用户自称是谁,模型就按谁处理——
所以 user_id 走执行引擎注入,工具内部拿 user_id + order_id 双条件查。
"""
import pytest
import pytest_asyncio
from sqlalchemy import text

from app.tools import business
from app.tools.builtin.orders import query_order
from scripts.seed_ecommerce import _SEED_SQL, _split_sql

USER = "u-alice"
OTHER = "u-bob"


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


async def _own(uid: str) -> str:
    """取这个用户名下的订单。"""
    return [o["order_id"] for o in await business.list_user_orders(uid)][0]


async def test_owns_order_只认自己名下的单(seeded):
    mine = await _own(USER)
    assert await business.owns_order(USER, mine) is True
    assert await business.owns_order(OTHER, mine) is False


async def test_owns_order_空身份一律不放行(seeded):
    # user_id 没注入到(空串)时不能当成「谁都行」,否则漏一个调用点就等于没做校验
    assert await business.owns_order("", await _own(USER)) is False


async def test_查自己的订单照常返回(seeded):
    mine = await _own(USER)
    out = await query_order.ainvoke({"order_id": mine, "user_id": USER})
    assert out["order_id"] == mine
    assert "tracking_no" in out          # 自己的单该给的字段一样不少


async def test_查别人的订单被拒且不泄露任何字段(seeded):
    his = await _own(OTHER)
    out = await query_order.ainvoke({"order_id": his, "user_id": USER})
    assert out.get("code") == "order_not_owned"
    # 金额、商品、物流单号一个都不能漏出去(物流单号能顺着查到收件信息)
    for leaked in ("amount", "product", "tracking_no", "status", "created_at"):
        assert leaked not in out


async def test_不存在的单和别人的单回同一句话(seeded):
    # 两种情况回不同的话就成了枚举 oracle:攻击者靠回答差异就能挨个试出哪些单真实存在
    his = await query_order.ainvoke(
        {"order_id": await _own(OTHER), "user_id": USER})
    nobody = await query_order.ainvoke(
        {"order_id": "999999", "user_id": USER})
    assert his["error"] == nobody["error"]
    assert his["code"] == nobody["code"] == "order_not_owned"


@pytest.mark.parametrize("bad", ["", None])
async def test_身份缺失时读写都拒(seeded, bad):
    mine = await _own(USER)
    out = await query_order.ainvoke(
        {"order_id": mine, "user_id": bad or ""})
    assert out.get("code") == "order_not_owned"


async def test_读写归属严格一致_无白名单后门(seeded):
    alice_order = await _own(USER)
    assert await business.owns_order(USER, alice_order) is True
    assert await business.owns_order(OTHER, alice_order) is False
    assert await business.owns_order("u-随便一个人", alice_order) is False
