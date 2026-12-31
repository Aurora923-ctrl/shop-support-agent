import pytest
from pydantic import ValidationError

from app.graph import refund_flow
from app.schemas.actions import ResumeRequest
from langchain_core.messages import HumanMessage


@pytest.mark.asyncio
async def test_description_is_collected_before_refund_form(monkeypatch):
    seen = {}

    def fake_interrupt(payload):
        seen["interrupt"] = payload
        return {"refund_description": "  通电以后无法启动  "}

    monkeypatch.setattr(refund_flow, "interrupt", fake_interrupt)
    result = await refund_flow.collect_refund_description({
        "refund_item": {"order_item_id": 7, "product_name": "咖啡机"},
    })

    assert seen["interrupt"]["type"] == "describe_refund_issue"
    assert seen["interrupt"]["item"]["order_item_id"] == 7
    assert result == {"refund_description": "通电以后无法启动"}


@pytest.mark.asyncio
async def test_description_reuses_verbatim_issue_candidate_without_interrupt(monkeypatch):
    def unexpected_interrupt(_payload):
        raise AssertionError("a complete original issue should be reused")

    monkeypatch.setattr(refund_flow, "interrupt", unexpected_interrupt)
    result = await refund_flow.collect_refund_description({
        "refund_item": {"order_item_id": 7, "product_name": "咖啡机"},
        "entities": {"refund_issue_quote": "通电以后无法启动"},
        "messages": [HumanMessage("咖啡机通电以后无法启动，我想退款")],
    })
    assert result == {"refund_description": "通电以后无法启动"}


@pytest.mark.asyncio
async def test_refund_intent_or_non_verbatim_issue_still_prompts(monkeypatch):
    seen = {}

    def fake_interrupt(payload):
        seen.update(payload)
        return {"refund_description": "具体问题是无法正常启动"}

    monkeypatch.setattr(refund_flow, "interrupt", fake_interrupt)
    result = await refund_flow.collect_refund_description({
        "refund_item": {"order_item_id": 7, "product_name": "咖啡机"},
        "entities": {"refund_issue_quote": "商品有质量问题"},
        "messages": [HumanMessage("咖啡机有质量问题，我要退款")],
    })
    assert seen["type"] == "describe_refund_issue"
    assert result["refund_description"] == "具体问题是无法正常启动"


@pytest.mark.asyncio
async def test_unique_owned_order_is_selected_without_interrupt(monkeypatch):
    orders = [{"order_id": "OWN-1001", "product": "咖啡机"}]
    items = [{"order_item_id": 7, "product_name": "咖啡机"}]

    async def list_orders(user_id):
        assert user_id == "u1"
        return orders

    async def list_items(user_id, order_id):
        assert (user_id, order_id) == ("u1", "OWN-1001")
        return items

    monkeypatch.setattr(refund_flow.shop_repository, "list_orders_by_user", list_orders)
    monkeypatch.setattr(refund_flow.shop_repository, "list_owned_order_items", list_items)
    monkeypatch.setattr(refund_flow, "interrupt", lambda _payload: pytest.fail("unexpected interrupt"))
    result = await refund_flow.select_refund_order({"user_id": "u1", "messages": [
        HumanMessage("咖啡机出了问题，申请退款")
    ]})
    assert result["order_id"] == "OWN-1001"
    assert result["refund_items"] == items


@pytest.mark.asyncio
async def test_invalid_explicit_order_never_falls_back_to_unique_owned_order(monkeypatch):
    orders = [{"order_id": "OWN-1001", "product": "咖啡机"}]
    seen = {}

    async def list_orders(_user_id):
        return orders

    async def list_items(_user_id, _order_id):
        return []

    def fake_interrupt(payload):
        seen.update(payload)
        return "OWN-1001"

    monkeypatch.setattr(refund_flow.shop_repository, "list_orders_by_user", list_orders)
    monkeypatch.setattr(refund_flow.shop_repository, "list_owned_order_items", list_items)
    monkeypatch.setattr(refund_flow, "interrupt", fake_interrupt)
    result = await refund_flow.select_refund_order({
        "user_id": "u1", "entities": {"order_id": "OTHER-999"},
        "messages": [HumanMessage("订单号 OTHER-999 的商品申请退款")],
    })
    assert "无法验证" in seen["message"]
    assert result["order_id"] == "OWN-1001"


@pytest.mark.asyncio
async def test_multiple_explicit_order_references_require_choice(monkeypatch):
    orders = [{"order_id": "OWN-1001"}, {"order_id": "OWN-2002"}]
    seen = {}

    async def list_orders(_user_id):
        return orders

    async def list_items(_user_id, order_id):
        return [{"order_item_id": 1, "order_id": order_id}]

    def fake_interrupt(payload):
        seen.update(payload)
        return "OWN-2002"

    monkeypatch.setattr(refund_flow.shop_repository, "list_orders_by_user", list_orders)
    monkeypatch.setattr(refund_flow.shop_repository, "list_owned_order_items", list_items)
    monkeypatch.setattr(refund_flow, "interrupt", fake_interrupt)
    result = await refund_flow.select_refund_order({
        "user_id": "u1", "messages": [HumanMessage("订单号 OWN-1001 和订单号 OWN-2002 的商品")],
    })
    assert "无法验证" in seen["message"]
    assert result["order_id"] == "OWN-2002"


@pytest.mark.asyncio
async def test_single_item_and_unique_product_mention_skip_selection(monkeypatch):
    item = {"order_item_id": 7, "product_name": "智能咖啡机 家庭装"}
    monkeypatch.setattr(refund_flow, "interrupt", lambda _payload: pytest.fail("unexpected interrupt"))

    one_item = await refund_flow.select_refund_item({"refund_items": [item]})
    assert one_item["refund_item"] == item

    matched = await refund_flow.select_refund_item({
        "refund_items": [item, {"order_item_id": 8, "product_name": "猫砂盆"}],
        "entities": {"refund_product_mentions": ["咖啡机"]},
        "messages": [HumanMessage("咖啡机无法启动，我想退款")],
    })
    assert matched["refund_item"] == item


@pytest.mark.asyncio
async def test_issue_for_different_product_is_not_prefilled(monkeypatch):
    seen = {}

    def fake_interrupt(payload):
        seen.update(payload)
        return {"refund_description": "猫砂盆的故障是无法联网"}

    monkeypatch.setattr(refund_flow, "interrupt", fake_interrupt)
    result = await refund_flow.collect_refund_description({
        "refund_item": {"order_item_id": 7, "product_name": "咖啡机"},
        "refund_items": [
            {"order_item_id": 7, "product_name": "咖啡机"},
            {"order_item_id": 8, "product_name": "猫砂盆"},
        ],
        "entities": {
            "refund_product_mentions": ["猫砂盆"],
            "refund_issue_quote": "猫砂盆的故障是无法联网",
        },
        "messages": [HumanMessage("猫砂盆的故障是无法联网，但咖啡机也要退款")],
    })
    assert seen["type"] == "describe_refund_issue"
    assert result["refund_description"] == "猫砂盆的故障是无法联网"


@pytest.mark.asyncio
async def test_refund_action_carries_the_collected_description():
    result = await refund_flow.refund_reply({
        "refund_item": {
            "order_item_id": 7, "product_name": "咖啡机",
            "quantity": 1, "line_amount": "25.00",
        },
        "refund_description": "通电以后无法启动",
        "order_id": "R-1", "conversation_id": 9,
        "refund_items": [{"order_item_id": 7, "product_name": "咖啡机"}],
        "order_data": {"orders": [{"order_id": "R-1"}]},
    })

    draft = result["suggested_actions"][0]["draft"]
    assert draft["description"] == "通电以后无法启动"
    assert draft["order_item_id"] == 7
    assert draft["item_options"][0]["order_item_id"] == 7
    assert draft["order_options"][0]["order_id"] == "R-1"
    assert "准备退款申请" in result["answer"]
    assert "政策检索" not in result["answer"]
    assert "政策参考" not in result["answer"]


def test_resume_request_rejects_blank_refund_description():
    with pytest.raises(ValidationError):
        ResumeRequest(conversation_id=9, refund_description="    ")

    request = ResumeRequest(
        conversation_id=9, refund_description="  通电以后无法启动  ")
    assert request.refund_description == "通电以后无法启动"


@pytest.mark.asyncio
async def test_refund_status_reply_is_read_only(monkeypatch):
    async def fake_status(order_id):
        return {
            "order_id": order_id, "return_code": "AUDITING",
            "scope": "item", "case_id": "RC-1", "product_name": "咖啡机",
            "updated_at": "2026-11-16 10:00:00",
        }

    monkeypatch.setattr(refund_flow.shop_repository, "get_refund_status", fake_status)
    result = await refund_flow.refund_status_reply({"order_id": "R-1"})
    assert "正在审核" in result["answer"]
    assert "RC-1" in result["answer"]
    assert result["trace"]["route"] == "refund_status_flow"
    assert "suggested_actions" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "expected"), [
    ("awaiting_evidence", "补充图片"), ("awaiting_information", "补充信息"),
    ("manual_review", "人工审核"), ("awaiting_confirmation", "尚未发起退款"),
    ("refund_pending", "结果尚未确认"), ("refund_failed", "明确返回失败"),
    ("refunded", "已经完成"), ("rejected", "未通过"), ("cancelled", "已经取消"),
])
async def test_status_uses_actual_case_state(monkeypatch, status, expected):
    async def lookup(_):
        return {"case_status": status, "return_code": "AUDITING", "case_id": "RC-1"}

    monkeypatch.setattr(refund_flow.shop_repository, "get_refund_status", lookup)
    result = await refund_flow.refund_status_reply({"order_id": "OWN-1"})
    assert expected in result["answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", ["order", "item", "description"])
async def test_real_checkpoint_can_cancel_each_preparation_step(monkeypatch, cancel_at):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import StateGraph, START, END
    from langgraph.types import Command
    from app.graph.state import ConversationState

    async def orders(_):
        return [{"order_id": "OWN-1001"}, {"order_id": "OWN-2002"}]

    async def items(*_):
        return [{"order_item_id": 1, "product_name": "饮水机"},
                {"order_item_id": 2, "product_name": "猫砂盆"}]

    monkeypatch.setattr(refund_flow.shop_repository, "list_orders_by_user", orders)
    monkeypatch.setattr(refund_flow.shop_repository, "list_owned_order_items", items)
    builder = StateGraph(ConversationState)
    steps = [("order", refund_flow.select_refund_order), ("item", refund_flow.select_refund_item),
             ("description", refund_flow.collect_refund_description), ("reply", refund_flow.refund_reply)]
    previous = START
    for name, node in steps:
        builder.add_node(name, node)
        builder.add_edge(previous, name)
        previous = name
    builder.add_edge(previous, END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "cancel-example"}}
    result = await graph.ainvoke({"user_id": "u1", "conversation_id": 1,
                                "messages": [HumanMessage("我要退款")]}, config)
    if cancel_at != "order":
        result = await graph.ainvoke(Command(resume="OWN-1001"), config)
    if cancel_at == "description":
        result = await graph.ainvoke(Command(resume={"order_item_id": 1}), config)
    assert "__interrupt__" in result
    result = await graph.ainvoke(Command(resume={"cancelled": True}), config)
    assert "未创建退款案件" in result["answer"]
    assert result["suggested_actions"] == []
    assert not result["refund_item"] and not result["refund_description"]
    assert not (await graph.aget_state(config)).next
    # A new request can enter normally on the same thread.
    next_turn = await graph.ainvoke({"refund_selection_cancelled": False,
                                   "messages": [HumanMessage("重新申请退款")]}, config)
    assert next_turn["__interrupt__"][0].value["type"] == "select_order"


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["choose", "cancel", "explicit"])
async def test_multiple_refund_cases_require_an_owned_selection(monkeypatch, choice):
    cases = [{"case_id": "RC-DRINK", "product_name": "饮水机", "case_status": "awaiting_evidence"},
             {"case_id": "RC-LITTER", "product_name": "猫砂盆", "case_status": "refund_failed"}]

    async def lookup(_):
        return {"return_code": "MULTIPLE", "cases": cases}

    selections = iter([{"refund_case_id": "FOREIGN"}, {"refund_case_id": "RC-LITTER"}])
    seen = []

    def pick(payload):
        seen.append(payload)
        return {"cancelled": True} if choice == "cancel" else next(selections)

    monkeypatch.setattr(refund_flow.shop_repository, "get_refund_status", lookup)
    monkeypatch.setattr(refund_flow, "interrupt", pick)
    result = await refund_flow.refund_status_reply({
        "order_id": "OWN-1", "messages": [HumanMessage("查询饮水机退款" if choice == "explicit" else "退款进度")]})
    if choice == "cancel":
        assert "已取消" in result["answer"]
    elif choice == "explicit":
        assert "RC-DRINK" in result["answer"] and not seen
    else:
        assert len(seen) == 2 and seen[0]["cases"] == cases
        assert "明确返回失败" in result["answer"] and "RC-LITTER" in result["answer"]


@pytest.mark.asyncio
async def test_status_with_no_owned_orders_does_not_interrupt(monkeypatch):
    async def orders(_):
        return []

    monkeypatch.setattr(refund_flow.shop_repository, "list_orders_by_user", orders)
    monkeypatch.setattr(refund_flow, "interrupt", lambda _: pytest.fail("empty chooser"))
    selected = await refund_flow.select_refund_status_order({"user_id": "u1"})
    assert "没有找到" in (await refund_flow.refund_status_reply(selected))["answer"]
