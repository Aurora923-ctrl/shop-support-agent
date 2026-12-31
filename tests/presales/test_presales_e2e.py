"""售前端到端（E2E）真实案例：连真实测试库，驱动完整 build_graph。

与节点级测试的区别：
- products / inventory / cart_drafts / cart_items 全部真实写入测试 MySQL，不 mock 仓储；
- 走真实 LangGraph 条件边与真实 interrupt，用 Command(resume=...) 恢复；
- 仅把与本链路无关的周边落库（消息追加、审计写入）替换为 no-op，避免 conversations 外键干扰；
- 推荐理由用确定性 FakeChatModel，覆盖合规、provenance 拦截重写、持续违规降级三条路径。

规格见 docs/设计与计划/specs/2026-11-18-售前导购.md。
"""
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import select
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.db import cart_repository, repository
from app.db.models import CartDraft, CartItem, Inventory, Product, ProductCategory
from app.graph import nodes, presales_flow as ps
from app.graph.build import build_graph
from app.graph.runtime import _graph_input
from app.tools import registry

# product_id, name, spec, price, warranty_months, stock
PRODUCTS = [
    ("P1001", "智能猫砂盆", "标准装", 899.00, 12, 120),
    ("P1002", "半自动猫砂盆", "标准装", 399.00, 12, 80),
    ("P1003", "简易猫砂盆", "家庭装", 199.00, 6, 0),     # 缺货
    ("P1004", "开放式猫砂盆", "试用装", 99.00, 6, 50),
    ("P1005", "猫爬架", "标准装", 259.00, 12, 30),
]

# 预算 500 内、有货的猫砂盆：按价格升序为 P1004(99)、P1002(399)
COMPLIANT_REPLY = "AUTO"
FABRICATED_REPLY = {"recommendations": [
    {"product_id": "P9999", "reason_codes": ["top_ranked"]},
]}
GENERIC_REPLY = "AUTO"


# ---------------- 数据种子与通用装配 ----------------

@pytest_asyncio.fixture()
async def seeded(db_session_factory):
    async with db_session_factory() as s:
        for pid, name, spec, price, war, _stock in PRODUCTS:
            s.add(Product(product_id=pid, name=name, spec=spec,
                          price=price, warranty_months=war))
        await s.flush()
        for pid, *_rest, stock in PRODUCTS:
            s.add(Inventory(product_id=pid, stock=stock))
        for pid, category in (
            ("P1001", "智能猫砂盆"), ("P1002", "智能猫砂盆"),
            ("P1003", "智能猫砂盆"), ("P1004", "智能猫砂盆"),
            ("P1005", "猫爬架"),
        ):
            s.add(ProductCategory(product_id=pid, category=category))
        await s.commit()
    return db_session_factory


class _FakeResp:
    def __init__(self, content):
        self.content = content


class FakeChatModel:
    """每次 ainvoke 弹出一条预置文本；记录调用次数。"""

    def __init__(self, contents):
        self._contents = list(contents)
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        if self._contents:
            return _FakeResp(self._contents.pop(0))
        return _FakeResp("（无更多预置内容）")


def _fake_task(task, entities):
    async def classify(query, history="", workflow_state=""):
        values = entities or {}
        return SimpleNamespace(
            execution_route=task, resolved_query=query, clarification=None, entities={},
            order_id=values.get("order_id"), ticket_no=values.get("ticket_no"),
            refund_id=values.get("refund_id"),
            refund_product_mentions=values.get("refund_product_mentions"),
            refund_issue_quote=values.get("refund_issue_quote"),
            product_ids=values.get("product_ids"),
            cart_quantity=values.get("cart_quantity"),
        )
    return classify


@pytest.fixture()
def harness(monkeypatch):

    async def only_builtin():
        return registry.builtin_specs()

    async def no_append(*a, **k):
        return None

    async def no_audit(*a, **k):
        return 1

    pass  # references are resolved by the context task router
    monkeypatch.setattr(registry, "get_all_specs", only_builtin)
    monkeypatch.setattr(repository, "append_message", no_append)
    monkeypatch.setattr(repository, "insert_tool_audit", no_audit)
    monkeypatch.setattr(ps.settings, "presales_kb_enrichment_enabled", False)

    current_entities = {}

    def _catalog_rows():
        rows = [
            {"product_id": pid, "product_name": name, "spec": spec,
             "price": float(price), "warranty_months": warranty, "stock": stock}
            for pid, name, spec, price, warranty, stock in PRODUCTS
            if stock > 0
        ]
        ids = current_entities.get("product_ids") or []
        keyword = str(current_entities.get("keyword") or "").strip()
        budget = current_entities.get("budget_max")
        warranty_min = current_entities.get("warranty_min")
        rows = [row for row in rows
                if (not ids or row["product_id"] in ids)
                and (not keyword or keyword in row["product_name"])
                and (budget is None or row["price"] <= float(budget))
                and (warranty_min is None
                     or row["warranty_months"] >= float(warranty_min))]
        sort_by = current_entities.get("sort_by")
        if sort_by == "warranty_months":
            rows.sort(key=lambda row: (-row["warranty_months"], row["product_id"]))
        elif sort_by == "stock":
            rows.sort(key=lambda row: (-row["stock"], row["product_id"]))
        else:
            rows.sort(key=lambda row: (row["price"], row["product_id"]))
        return rows[:5]

    async def fake_sql_result(state):
        candidates = _catalog_rows()
        return {"presales_candidates": candidates,
                "presales_flow_status": "candidates_ready",
                "presales_parse_status": "ready",
                "presales_sql_status": "ready" if candidates else "empty",
                "presales_sql_result_kind": "products",
                "trace": {"presales_text_to_sql": {"status": "ready"}}}

    async def fake_fact_lookup(product_ids):
        by_id = {row["product_id"]: row for row in _catalog_rows()}
        return [by_id[pid] for pid in product_ids if pid in by_id]

    monkeypatch.setattr(ps, "_execute_text_to_sql", fake_sql_result)
    monkeypatch.setattr(ps.presales_sql_repository, "load_products_by_ids", fake_fact_lookup)

    def set_task(task, entities):
        current_entities.clear()
        current_entities.update(entities)
        monkeypatch.setattr(nodes.route_classifier, "classify", _fake_task(task, entities))

    def set_chat(contents):
        model = FakeChatModel(contents)

        async def call_recommendation_model(inputs):
            response = await model.ainvoke(inputs)
            content = response.content
            if content == "AUTO":
                candidates = json.loads(inputs["candidates"])
                content = {"recommendations": [{
                    "product_id": candidates[0]["product_id"],
                    "reason_codes": ["top_ranked"],
                }]}
            return ps._RecommendationPlan.model_validate(content)

        monkeypatch.setattr(ps, "_call_recommendation_model", call_recommendation_model)
        return model

    return set_task, set_chat


def _input(message, msg_id=1):
    return _graph_input("u1", message, 1, msg_id, "", 0)


def _config(thread):
    return {"configurable": {"thread_id": thread}}


async def _carts_and_items(factory):
    async with factory() as s:
        carts = list((await s.execute(select(CartDraft))).scalars())
        items = list((await s.execute(select(CartItem))).scalars())
        return carts, items


# ---------------- E2E 用例 ----------------

async def test_add_to_cart_creates_cart_with_snapshot(seeded, harness):
    """两轮分流：先推荐咨询，再明确加购→确认（绕开推荐模型），意向单真实落库。"""
    set_task, set_chat = harness
    set_task("product_recommendation", {"keyword": "猫砂盆", "budget_max": 500})
    model = set_chat([COMPLIANT_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    await graph.ainvoke(_input("500 以内有什么猫砂盆推荐", msg_id=1), _config("e2e-confirm"))
    assert model.calls == 1

    set_task("add_to_cart", {})
    pending = await graph.ainvoke(_input("帮我把刚才推荐的加入购物车", msg_id=2),
                                  _config("e2e-confirm"))
    assert model.calls == 1  # 加购支路彻底绕开推荐大模型
    intr = pending["__interrupt__"][0].value
    assert intr["type"] == "confirm_cart"
    # 确认卡含两个候选各 1 件（按价格升序），合计 99 + 399 = 498
    assert [it["product_id"] for it in intr["preview"]["items"]] == ["P1004", "P1002"]
    assert intr["preview"]["total_amount"] == 498.00

    state = await graph.ainvoke(Command(resume={"confirmed": True}),
                                _config("e2e-confirm"))

    assert state["cart_created"] is True
    assert state["presales_flow_status"] == "completed"
    assert "尚未支付" in state["answer"]

    carts, items = await _carts_and_items(seeded)
    assert len(carts) == 1 and len(items) == 2
    cart = carts[0]
    assert cart.user_id == "u1" and cart.status == "draft"
    assert float(cart.total_amount) == 498.00
    assert cart.idempotency_key == "cart:1:2"
    by_pid = {it.product_id: it for it in items}
    assert by_pid["P1002"].product_name_snapshot == "半自动猫砂盆"
    assert float(by_pid["P1002"].unit_price) == 399.00
    assert float(by_pid["P1004"].unit_price) == 99.00
    assert all(it.quantity == 1 for it in items)


async def test_add_to_cart_ordinal_and_quantity(seeded, harness):
    """两轮分流：推荐后说'把第二款加两个'，精准选中第 2 款且数量为 2，不调推荐模型。"""
    set_task, set_chat = harness
    set_task("product_recommendation", {"keyword": "猫砂盆", "budget_max": 500})
    model = set_chat([COMPLIANT_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    await graph.ainvoke(_input("500 以内有什么猫砂盆推荐", msg_id=1), _config("e2e-ordinal"))
    assert model.calls == 1

    set_task("add_to_cart", {})
    pending = await graph.ainvoke(_input("把第二款加两个", msg_id=2), _config("e2e-ordinal"))
    assert model.calls == 1
    intr = pending["__interrupt__"][0].value
    assert intr["preview"]["items"] == [{
        "product_id": "P1002", "product_name": "半自动猫砂盆", "spec": "标准装",
        "unit_price": 399.0, "quantity": 2, "available": True,
    }]
    assert intr["preview"]["total_amount"] == 798.00

    state = await graph.ainvoke(Command(resume={"confirmed": True}), _config("e2e-ordinal"))
    assert state["cart_created"] is True


async def test_cancel_is_hard_zero_write(seeded, harness):
    """加购确认时取消：不产生任何意向单与明细。"""
    set_task, set_chat = harness
    set_task("add_to_cart", {"product_ids": ["P1004", "P1002"]})
    set_chat([])

    graph = build_graph(checkpointer=InMemorySaver())
    await graph.ainvoke(_input("帮我加购 P1004 和 P1002"), _config("e2e-cancel"))
    state = await graph.ainvoke(Command(resume={"confirmed": False}),
                                _config("e2e-cancel"))

    assert state["presales_flow_status"] == "cancelled"
    carts, items = await _carts_and_items(seeded)
    assert carts == [] and items == []


async def test_recommend_consult_does_not_auto_cart(seeded, harness):
    """纯推荐咨询：不弹加购卡、不写库，只给出"可加购"建议动作。"""
    set_task, set_chat = harness
    set_task("product_recommendation",
               {"keyword": "猫砂盆", "budget_max": 500})
    set_chat([COMPLIANT_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    state = await graph.ainvoke(_input("500 以内有什么猫砂盆推荐"),
                                _config("e2e-consult"))

    assert "__interrupt__" not in state
    assert state["presales_flow_status"] == "recommended"
    assert state["suggested_actions"][0]["type"] == "add_to_cart"
    carts, items = await _carts_and_items(seeded)
    assert carts == [] and items == []


async def test_compare_consult_does_not_auto_cart(seeded, harness):
    """对比咨询：同样不自动加购、零写入。"""
    set_task, set_chat = harness
    set_task("product_recommendation", {"product_ids": ["P1001", "P1005"]})
    set_chat([GENERIC_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    state = await graph.ainvoke(_input("对比一下这两个"), _config("e2e-cmp-consult"))

    assert "__interrupt__" not in state
    assert state["suggested_actions"][0]["type"] == "add_to_cart"
    carts, items = await _carts_and_items(seeded)
    assert carts == [] and items == []


async def test_no_candidate_returns_script_and_handoff(seeded, harness):
    """无候选：保守话术 + 转人工建议，不弹确认卡、不写库。"""
    set_task, set_chat = harness
    # 带预算避免命中新增的澄清分支，本用例专测"检索零候选"出口。
    set_task("product_recommendation", {"keyword": "火星飞船", "budget_max": 100})
    set_chat([GENERIC_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    state = await graph.ainvoke(_input("有什么火星飞船推荐"), _config("e2e-none"))

    assert "__interrupt__" not in state
    assert state["presales_flow_status"] == "no_candidate"
    assert state["suggested_actions"][0]["type"] == "transfer_human"
    carts, items = await _carts_and_items(seeded)
    assert carts == [] and items == []


async def test_provenance_blocks_fabrication_then_rewrite_passes(seeded, harness):
    """模型先编候选外商品，provenance 拦截；第二版合规后通过。"""
    set_task, set_chat = harness
    set_task("product_recommendation",
               {"keyword": "猫砂盆", "budget_max": 500})
    model = set_chat([FABRICATED_REPLY, COMPLIANT_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    state = await graph.ainvoke(_input("500 以内有什么猫砂盆推荐"), _config("e2e-rewrite"))

    assert model.calls == 2                      # 重写一次
    assert "P9999" not in state["answer"]
    assert state["presales_flow_status"] == "recommended"


async def test_persistent_fabrication_falls_back_to_template(seeded, harness):
    """咨询场景模型始终编造：重写超限后降级确定性模板（最低价候选），直接结束、不弹加购。"""
    set_task, set_chat = harness
    set_task("product_recommendation",
               {"keyword": "猫砂盆", "budget_max": 500})
    model = set_chat([FABRICATED_REPLY, FABRICATED_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    state = await graph.ainvoke(_input("500 以内有什么猫砂盆推荐"),
                                _config("e2e-template"))

    assert model.calls == 2
    assert "__interrupt__" not in state
    recommendation = state["answer"]
    assert "P9999" not in recommendation
    # 确定性模板选最低价候选 P1004
    assert "P1004" in recommendation and "¥99.00" in recommendation


async def test_compare_by_named_product_ids(seeded, harness, monkeypatch):
    """点名对比：只回查指定商品，顺序与入参对齐、不补造缺失。

    偏好重排默认开启后，对比表按 spec §4.5 走重排顺序；本用例只测"点名回查"
    契约，故显式关闭重排，避免两套语义混在一起。
    """
    from app.graph import presales_flow as ps
    monkeypatch.setattr(ps.settings, "presales_rank_enabled", False)
    set_task, set_chat = harness
    set_task("product_recommendation", {"product_ids": ["P1001", "P1005"]})
    set_chat([GENERIC_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    state = await graph.ainvoke(_input("对比一下这两个"), _config("e2e-compare"))

    candidates = state["presales_candidates"]
    assert [c["product_id"] for c in candidates] == ["P1001", "P1005"]


async def test_add_to_cart_named_ids_only_adds_specified(seeded, harness):
    """点名加购：只加用户指定的商品，不把整个检索结果都加进去。"""
    set_task, set_chat = harness
    set_task("add_to_cart", {"product_ids": ["P1001"]})
    set_chat([GENERIC_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    pending = await graph.ainvoke(_input("把这个加购物车"), _config("e2e-named-cart"))

    intr = pending["__interrupt__"][0].value
    assert [it["product_id"] for it in intr["preview"]["items"]] == ["P1001"]
    assert intr["preview"]["total_amount"] == 899.00

    state = await graph.ainvoke(Command(resume={"confirmed": True}),
                                _config("e2e-named-cart"))
    assert state["cart_created"] is True
    carts, items = await _carts_and_items(seeded)
    assert len(carts) == 1 and len(items) == 1
    assert items[0].product_id == "P1001"


async def test_price_change_requires_second_confirmation(seeded, harness):
    """用户首次确认后价格变化：不写库，刷新确认卡，二次确认才落库。"""
    set_task, set_chat = harness
    set_task("add_to_cart", {"product_ids": ["P1001"]})
    set_chat([COMPLIANT_REPLY])
    graph = build_graph(checkpointer=InMemorySaver())
    cfg = _config("e2e-price-reconfirm")

    pending = await graph.ainvoke(_input("把 P1001 加购物车"), cfg)
    assert pending["__interrupt__"][0].value["preview"]["total_amount"] == 899.0
    async with seeded() as session:
        product = await session.get(Product, "P1001")
        product.price = 999.0
        await session.commit()

    reconfirm = await graph.ainvoke(Command(resume={"confirmed": True}), cfg)
    interrupt_value = reconfirm["__interrupt__"][0].value
    assert interrupt_value["type"] == "confirm_cart"
    assert interrupt_value["preview"]["total_amount"] == 999.0
    assert "价格" in interrupt_value["preview"]["notice"]
    carts, items = await _carts_and_items(seeded)
    assert carts == [] and items == []

    completed = await graph.ainvoke(Command(resume={"confirmed": True}), cfg)
    assert completed["cart_created"] is True
    carts, items = await _carts_and_items(seeded)
    assert len(carts) == 1 and len(items) == 1
    assert float(carts[0].total_amount) == 999.0


async def test_stock_change_stops_cart_write(seeded, harness):
    """确认卡后库存变为零：停止加购并说明未预留库存。"""
    set_task, set_chat = harness
    set_task("add_to_cart", {"product_ids": ["P1001"]})
    set_chat([COMPLIANT_REPLY])
    graph = build_graph(checkpointer=InMemorySaver())
    cfg = _config("e2e-stock-recheck")

    await graph.ainvoke(_input("把 P1001 加购物车"), cfg)
    async with seeded() as session:
        inventory = await session.get(Inventory, "P1001")
        inventory.stock = 0
        await session.commit()

    state = await graph.ainvoke(Command(resume={"confirmed": True}), cfg)
    assert state["presales_flow_status"] == "unavailable"
    assert "库存不足" in state["answer"] and "未预留库存" in state["answer"]
    carts, items = await _carts_and_items(seeded)
    assert carts == [] and items == []


async def test_repeated_resume_with_same_idempotency_no_duplicate(seeded, harness):
    """同一幂等键重放：只保留一个意向单，不重复写入。"""
    set_task, set_chat = harness
    set_task("add_to_cart", {"product_ids": ["P1004", "P1002"]})
    set_chat([])

    graph = build_graph(checkpointer=InMemorySaver())
    cfg = _config("e2e-idem")
    await graph.ainvoke(_input("帮我加购 P1004 和 P1002"), cfg)
    await graph.ainvoke(Command(resume={"confirmed": True}), cfg)
    # 同一会话、同一 msg_id 再次确认（幂等键不变）
    await graph.ainvoke(Command(resume={"confirmed": True}), cfg)

    carts, _items = await _carts_and_items(seeded)
    assert len(carts) == 1


async def test_invalid_resume_cannot_authorize_write(seeded, harness):
    """非法 resume（非布尔确认）：判定取消，零写入。"""
    set_task, set_chat = harness
    set_task("add_to_cart", {"product_ids": ["P1004", "P1002"]})
    set_chat([])

    graph = build_graph(checkpointer=InMemorySaver())
    cfg = _config("e2e-invalid")
    await graph.ainvoke(_input("帮我加购 P1004 和 P1002"), cfg)
    state = await graph.ainvoke(Command(resume={"confirmed": "true"}), cfg)

    assert state["presales_flow_status"] == "cancelled"
    carts, items = await _carts_and_items(seeded)
    assert carts == [] and items == []


async def test_tight_budget_returns_single_candidate(seeded, harness):
    """预算 100：仅 P1004 一个候选。"""
    set_task, set_chat = harness
    set_task("product_recommendation",
               {"keyword": "猫砂盆", "budget_max": 100})
    set_chat([GENERIC_REPLY])

    graph = build_graph(checkpointer=InMemorySaver())
    state = await graph.ainvoke(_input("100 以内有什么猫砂盆"), _config("e2e-tight"))

    candidates = state["presales_candidates"]
    assert [c["product_id"] for c in candidates] == ["P1004"]


async def test_cart_repository_merges_quantity_same_active_draft(seeded):
    """仓储层：不同幂等键、同用户活跃草稿，相同商品数量合并，金额重算。"""
    first = await cart_repository.upsert_cart(
        "u1", 1, [{"product_id": "P1002", "quantity": 1}], "cart:1:1")
    second = await cart_repository.upsert_cart(
        "u1", 1, [{"product_id": "P1002", "quantity": 2}], "cart:1:2")

    assert first["cart_no"] == second["cart_no"]
    p1002 = next(it for it in second["items"] if it["product_id"] == "P1002")
    assert p1002["quantity"] == 3
    assert float(second["total_amount"]) == 399.00 * 3
    carts, _items = await _carts_and_items(seeded)
    assert len(carts) == 1


async def test_new_message_while_cart_pending_is_rejected(seeded, harness, monkeypatch):
    """浏览器实测缺陷回归：LangGraph 同 thread 新输入会丢弃挂起的确认卡。
    preflight 必须探测到挂起 interrupt，API 层据此 409 拒收新消息（fail-closed），
    保证用户随后点"确认加购"仍按原预览写库。"""
    from app.graph import runtime

    set_task, set_chat = harness
    set_task("add_to_cart", {"product_ids": ["P1004", "P1002"]})
    set_chat([])

    graph = build_graph(checkpointer=InMemorySaver())
    # thread_id 必须与 conversation_id 一致（preflight 按 conv.id 拼 thread）
    cfg = _config("1")
    pending = await graph.ainvoke(_input("帮我加购 P1004 和 P1002", msg_id=10), cfg)
    assert pending["__interrupt__"][0].value["type"] == "confirm_cart"
    preview_ids = [it["product_id"] for it in
                   pending["__interrupt__"][0].value["preview"]["items"]]
    assert preview_ids == ["P1004", "P1002"]

    # preflight 探测:有挂起 → API 层会 409,新消息根本进不了图
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)

    class _Conv:
        id = 1
        control_mode = "bot"
        control_version = 0

    async def owned(user_id, cid):
        return _Conv()

    monkeypatch.setattr(runtime, "_owned_conversation", owned)
    pf = await runtime.preflight_turn("u1", 1)
    assert pf["pending_interrupt"] == "confirm_cart"

    # 用户点"确认加购":resume 恢复挂起的 confirm_cart,按原预览写库
    state = await graph.ainvoke(Command(resume={"confirmed": True}), cfg)
    assert state["cart_created"] is True
    carts, items = await _carts_and_items(seeded)
    assert len(carts) == 1
    assert sorted(it.product_id for it in items) == ["P1002", "P1004"]
    assert float(carts[0].total_amount) == 399.00 + 99.00

    # 确认后挂起清除,preflight 放行
    pf2 = await runtime.preflight_turn("u1", 1)
    assert pf2["pending_interrupt"] is None


