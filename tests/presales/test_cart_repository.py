"""意向单仓储数据库集成测试：建草稿、数量合并、幂等、无效商品跳过、活跃草稿查询。"""
from sqlalchemy import select

from app.db import cart_repository
from app.db.models import CartDraft, Inventory, Product


async def _seed_products(factory):
    async with factory() as s:
        s.add_all([
            Product(product_id="P1001", name="智能猫砂盆", spec="标准装",
                    price=899.0, warranty_months=12),
            Product(product_id="P1003", name="猫粮", spec="标准装",
                    price=189.0, warranty_months=6),
        ])
        await s.flush()  # 先落商品，满足 inventory 的外键约束
        s.add_all([
            Inventory(product_id="P1001", stock=120),
            Inventory(product_id="P1003", stock=300),
        ])
        await s.commit()


async def test_upsert_creates_new_cart(db_session_factory):
    await _seed_products(db_session_factory)
    result = await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1001", "quantity": 1}], "cart:7:3")
    assert result["cart_no"].startswith("C") and result["status"] == "draft"
    assert result["total_amount"] == 899.0
    assert result["items"][0]["product_id"] == "P1001"


async def test_upsert_merges_same_product_quantity(db_session_factory):
    await _seed_products(db_session_factory)
    await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1001", "quantity": 1}], "cart:7:3")
    result = await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1001", "quantity": 2}], "cart:7:4")
    assert len(result["items"]) == 1
    assert result["items"][0]["quantity"] == 3
    assert result["total_amount"] == 2697.0


async def test_upsert_adds_different_product(db_session_factory):
    await _seed_products(db_session_factory)
    await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1001", "quantity": 1}], "cart:7:3")
    result = await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1003", "quantity": 1}], "cart:7:4")
    assert len(result["items"]) == 2
    assert result["total_amount"] == 1088.0


async def test_same_idempotency_key_returns_existing(db_session_factory):
    await _seed_products(db_session_factory)
    first = await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1001", "quantity": 1}], "cart:same")
    second = await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1003", "quantity": 5}], "cart:same")
    assert first["cart_no"] == second["cart_no"]
    # 第二次请求被幂等拦截：P1003 未加入，仍只有 P1001 一条。
    assert len(second["items"]) == 1


async def test_invalid_product_id_skipped(db_session_factory):
    await _seed_products(db_session_factory)
    result = await cart_repository.upsert_cart(
        "u1", 7,
        [{"product_id": "P9999", "quantity": 1},
         {"product_id": "P1001", "quantity": 1}],
        "cart:7:3")
    assert len(result["items"]) == 1
    assert result["items"][0]["product_id"] == "P1001"


async def test_get_active_cart(db_session_factory):
    await _seed_products(db_session_factory)
    assert await cart_repository.get_active_cart("u1") is None
    await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1001", "quantity": 1}], "cart:7:3")
    active = await cart_repository.get_active_cart("u1")
    assert active is not None and active["cart_no"].startswith("C")


async def test_price_change_returns_new_preview_without_writing(db_session_factory):
    await _seed_products(db_session_factory)
    items = [{"product_id": "P1001", "quantity": 1}]
    expected = (await cart_repository.preview_cart("u1", items))["preview"]
    async with db_session_factory() as session:
        product = await session.get(Product, "P1001")
        product.price = 999.0
        await session.commit()

    result = await cart_repository.upsert_cart(
        "u1", 7, items, "cart:price-change", expected)
    assert result["result"] == "reconfirm"
    assert result["preview"]["items"][0]["unit_price"] == 999.0
    async with db_session_factory() as session:
        assert await session.scalar(select(CartDraft)) is None

    committed = await cart_repository.upsert_cart(
        "u1", 7, items, "cart:price-change", result["preview"])
    assert committed["result"] == "committed"
    assert committed["total_amount"] == 999.0


async def test_unavailable_item_is_not_added(db_session_factory):
    await _seed_products(db_session_factory)
    items = [{"product_id": "P1001", "quantity": 1}]
    expected = (await cart_repository.preview_cart("u1", items))["preview"]
    async with db_session_factory() as session:
        inventory = await session.get(Inventory, "P1001")
        inventory.stock = 0
        await session.commit()

    result = await cart_repository.upsert_cart(
        "u1", 7, items, "cart:out-of-stock", expected)
    assert result["result"] == "unavailable"
    async with db_session_factory() as session:
        assert await session.scalar(select(CartDraft)) is None


async def test_preview_includes_existing_draft_at_current_price(db_session_factory):
    await _seed_products(db_session_factory)
    await cart_repository.upsert_cart(
        "u1", 7, [{"product_id": "P1001", "quantity": 1}], "cart:first")
    async with db_session_factory() as session:
        product = await session.get(Product, "P1001")
        product.price = 999.0
        await session.commit()

    preview = await cart_repository.preview_cart(
        "u1", [{"product_id": "P1003", "quantity": 1}])
    assert preview["preview"]["total_amount"] == 1188.0
    assert [item["product_id"] for item in preview["preview"]["items"]] == [
        "P1001", "P1003"]
    assert preview["preview"]["items"][0]["unit_price"] == 999.0
