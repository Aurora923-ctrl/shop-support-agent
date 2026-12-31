"""售前意向单（购物车草稿）仓储。

设计要点：
- 写库的商品名称/单价一律从 products 表实时读取，不采用入参里的价格，避免被污染数据写入；
- 一个用户同一时刻只有一个活跃 draft，重复加购按 product_id 合并数量；
- 同一 idempotency_key 重复提交直接返回既有草稿，不重复插入；
- 不创建订单、不扣库存、不接支付，与 orders/refund 链路无写入交叉。

session 统一经 app.db.base.async_session，测试 monkeypatch 该入口即可切库。
"""
from datetime import datetime
from decimal import Decimal

from sqlalchemy import select

import app.db.base as db
from app.db.models import CartDraft, CartItem, Inventory, Product

_CART_SEQ = 0


def _gen_cart_no() -> str:
    """意向单号：C + 时间戳 + 进程内序列，风格对齐 repository._gen_ticket_no。"""
    global _CART_SEQ
    _CART_SEQ += 1
    return f"C{datetime.now():%Y%m%d%H%M%S}{_CART_SEQ:03d}"


def _serialize(cart: CartDraft, items: list[CartItem]) -> dict:
    return {
        "cart_id": cart.cart_id,
        "cart_no": cart.cart_no,
        "user_id": cart.user_id,
        "conversation_id": cart.conversation_id,
        "status": cart.status,
        "total_amount": float(cart.total_amount),
        "items": [
            {
                "product_id": it.product_id,
                "product_name": it.product_name_snapshot,
                "unit_price": float(it.unit_price),
                "quantity": it.quantity,
            }
            for it in items
        ],
    }


def _normalize_items(items: list[dict]) -> list[tuple[str, int]]:
    """归一出 (product_id, quantity)，过滤空 id 与非正数量。"""
    result = []
    for it in items or []:
        pid = str(it.get("product_id") or "").strip()
        try:
            qty = int(it.get("quantity") or 1)
        except (TypeError, ValueError):
            qty = 1
        if pid and qty > 0:
            result.append((pid, qty))
    return result


async def get_active_cart(user_id: str) -> dict | None:
    """取本人当前活跃草稿（含明细）；无草稿返回 None。"""
    async with db.async_session() as s:
        cart = await s.scalar(
            select(CartDraft)
            .where(CartDraft.user_id == user_id, CartDraft.status == "draft")
            .order_by(CartDraft.cart_id.desc())
        )
        if cart is None:
            return None
        items = list((await s.execute(
            select(CartItem)
            .where(CartItem.cart_id == cart.cart_id)
            .order_by(CartItem.id)
        )).scalars())
        return _serialize(cart, items)


async def _build_preview(session, user_id: str, requested: list[tuple[str, int]], *, lock=False):
    cart_query = (
        select(CartDraft)
        .where(CartDraft.user_id == user_id, CartDraft.status == "draft")
        .order_by(CartDraft.cart_id.desc())
    )
    if lock:
        cart_query = cart_query.with_for_update()
    cart = await session.scalar(cart_query)
    current_items = []
    if cart is not None:
        item_query = select(CartItem).where(CartItem.cart_id == cart.cart_id).order_by(CartItem.id)
        if lock:
            item_query = item_query.with_for_update()
        current_items = list((await session.execute(item_query)).scalars())

    quantities = {item.product_id: item.quantity for item in current_items}
    for product_id, quantity in requested:
        quantities[product_id] = quantities.get(product_id, 0) + quantity

    product_ids = list(quantities)
    products_query = select(Product).where(Product.product_id.in_(product_ids))
    inventory_query = select(Inventory).where(Inventory.product_id.in_(product_ids))
    if lock:
        products_query = products_query.with_for_update()
        inventory_query = inventory_query.with_for_update()
    products = {
        product.product_id: product
        for product in (await session.execute(products_query)).scalars()
    } if product_ids else {}
    inventories = {
        row.product_id: row.stock
        for row in (await session.execute(inventory_query)).scalars()
    } if product_ids else {}

    existing_by_id = {item.product_id: item for item in current_items}
    lines = []
    unavailable = []
    total = Decimal("0")
    for product_id, quantity in quantities.items():
        product = products.get(product_id)
        existing = existing_by_id.get(product_id)
        if product is None:
            name = existing.product_name_snapshot if existing else product_id
            spec = ""
            unit_price = existing.unit_price if existing else Decimal("0")
            available = False
        else:
            name = product.name
            spec = product.spec
            unit_price = product.price
            available = inventories.get(product_id, 0) >= quantity
        line = {
            "product_id": product_id,
            "product_name": name,
            "spec": spec,
            "unit_price": float(unit_price),
            "quantity": quantity,
            "available": available,
        }
        lines.append(line)
        total += Decimal(str(unit_price)) * quantity
        if not available:
            unavailable.append(line)
    return cart, current_items, {
        "items": lines,
        "total_amount": float(total.quantize(Decimal("0.01"))),
    }, unavailable


def _preview_signature(preview: dict) -> tuple:
    return (
        tuple(sorted(
            (str(item.get("product_id")), int(item.get("quantity", 0)),
             str(item.get("product_name") or ""), str(item.get("spec") or ""),
             Decimal(str(item.get("unit_price", 0))).quantize(Decimal("0.01")))
            for item in preview.get("items", [])
        )),
        Decimal(str(preview.get("total_amount", 0))).quantize(Decimal("0.01")),
    )


async def preview_cart(user_id: str, items: list[dict]) -> dict:
    """生成包含现有草稿合并结果的确认预览，不产生写入或库存预占。"""
    requested = _normalize_items(items)
    async with db.async_session() as session:
        _cart, _current_items, preview, unavailable = await _build_preview(
            session, user_id, requested)
        return {
            "status": "unavailable" if unavailable else "ready",
            "preview": preview,
            "unavailable_items": unavailable,
        }


async def upsert_cart(
    user_id: str, conversation_id: int, items: list[dict], idempotency_key: str,
    expected_preview: dict | None = None,
) -> dict:
    """确认加购后写入（或合并）本人活跃草稿，返回完整草稿。"""
    requested = _normalize_items(items)

    async with db.async_session() as s:
        # ① 幂等：同一 idempotency_key 已存在，直接返回既有草稿。
        existing_cart = await s.scalar(
            select(CartDraft).where(CartDraft.idempotency_key == idempotency_key)
        )
        if existing_cart is not None:
            existing_items = list((await s.execute(
                select(CartItem)
                .where(CartItem.cart_id == existing_cart.cart_id)
                .order_by(CartItem.id)
            )).scalars())
            return {**_serialize(existing_cart, existing_items), "result": "committed"}

        if expected_preview is not None:
            cart, current_items, preview, unavailable = await _build_preview(
                s, user_id, requested, lock=True)
            if unavailable:
                return {
                    "result": "unavailable",
                    "preview": preview,
                    "unavailable_items": unavailable,
                }
            if _preview_signature(preview) != _preview_signature(expected_preview):
                return {"result": "reconfirm", "preview": preview}

            if cart is None:
                cart = CartDraft(
                    cart_no=_gen_cart_no(), user_id=user_id,
                    conversation_id=conversation_id, status="draft",
                    idempotency_key=idempotency_key,
                    total_amount=Decimal("0"),
                )
                s.add(cart)
                await s.flush()

            products = {
                product.product_id: product
                for product in (await s.execute(select(Product).where(
                    Product.product_id.in_([line["product_id"] for line in preview["items"]])
                ))).scalars()
            }
            item_map = {item.product_id: item for item in current_items}
            for line in preview["items"]:
                product_id = line["product_id"]
                product = products[product_id]
                item = item_map.get(product_id)
                if item is None:
                    item = CartItem(
                        cart_id=cart.cart_id, product_id=product_id,
                        product_name_snapshot=product.name,
                        unit_price=product.price, quantity=line["quantity"],
                    )
                    s.add(item)
                else:
                    item.product_name_snapshot = product.name
                    item.unit_price = product.price
                    item.quantity = line["quantity"]
            cart.idempotency_key = idempotency_key
            cart.total_amount = Decimal(str(preview["total_amount"]))
            await s.flush()
            all_items = list((await s.execute(
                select(CartItem).where(CartItem.cart_id == cart.cart_id).order_by(CartItem.id)
            )).scalars())
            await s.commit()
            await s.refresh(cart)
            return {**_serialize(cart, all_items), "result": "committed"}

        # ② 商品真实事实（名称/价格只来自 products）。
        pids = [pid for pid, _ in requested]
        products: dict[str, Product] = {}
        if pids:
            for product in (await s.execute(
                select(Product).where(Product.product_id.in_(pids))
            )).scalars():
                products[product.product_id] = product

        # ③ 取本人活跃草稿，没有则新建。
        cart = await s.scalar(
            select(CartDraft)
            .where(CartDraft.user_id == user_id, CartDraft.status == "draft")
            .order_by(CartDraft.cart_id.desc())
        )
        if cart is None:
            cart = CartDraft(
                cart_no=_gen_cart_no(),
                user_id=user_id,
                conversation_id=conversation_id,
                status="draft",
                idempotency_key=idempotency_key,
                total_amount=Decimal("0"),
            )
            s.add(cart)
            await s.flush()  # 取得 cart_id

        # ④ 明细按 product_id 合并，无效商品号跳过。
        current_items = list((await s.execute(
            select(CartItem).where(CartItem.cart_id == cart.cart_id)
        )).scalars())
        item_map = {it.product_id: it for it in current_items}
        for pid, qty in requested:
            product = products.get(pid)
            if product is None:
                continue
            if pid in item_map:
                item_map[pid].quantity += qty
            else:
                new_item = CartItem(
                    cart_id=cart.cart_id,
                    product_id=pid,
                    product_name_snapshot=product.name,
                    unit_price=product.price,
                    quantity=qty,
                )
                s.add(new_item)
                item_map[pid] = new_item

        await s.flush()
        all_items = list((await s.execute(
            select(CartItem)
            .where(CartItem.cart_id == cart.cart_id)
            .order_by(CartItem.id)
        )).scalars())
        cart.total_amount = sum(
            (it.unit_price * it.quantity for it in all_items), Decimal("0"))
        await s.commit()
        await s.refresh(cart)
        return _serialize(cart, all_items)
