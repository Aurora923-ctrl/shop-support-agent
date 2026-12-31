import pytest_asyncio
from sqlalchemy import text

from app.tools import business
from app.tools.builtin.orders import query_order
from scripts.seed_ecommerce import _SEED_SQL, _split_sql

USER = "u-mock"

# query_logistics 内置版下线,物流查询由物流 MCP Server 接管(见 tests/tools/test_mcp_servers.py)


async def _insert_seed(factory) -> None:
    stmts = [s.strip() for s in _split_sql(
        _SEED_SQL.read_text(encoding="utf-8")) if s.strip()]
    async with factory() as session:
        for stmt in stmts:
            await session.execute(text(stmt))
        await session.commit()


@pytest_asyncio.fixture
async def seeded(db_session_factory):
    # 显式连隔离测试库并灌种子,不依赖开发库状态
    await _insert_seed(db_session_factory)
    return db_session_factory


async def test_query_order_deterministic_and_shaped(seeded):
    mine = (await business.list_user_orders(USER))[0]["order_id"]
    # 身份由执行引擎注入,查自己可见的单才有数据(归属校验见 tests/tools/test_order_ownership.py)
    r1 = await query_order.ainvoke({"order_id": mine, "user_id": USER})
    r2 = await query_order.ainvoke({"order_id": mine, "user_id": USER})
    assert r1 == r2                                  # 同一份真实数据,结果稳定
    assert r1["order_id"] == mine
    assert r1["status"] in {"待付款", "已付款", "已发货", "已签收"}
    assert r1["tracking_no"].startswith("SF")        # 物流单号,查物流需先拿它
