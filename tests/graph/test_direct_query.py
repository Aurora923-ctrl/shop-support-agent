import json

import pytest
from langchain_core.messages import ToolMessage

from app.graph import direct_query as dq


# ---------------- 命中判定（纯函数） ----------------

def base_state(**overrides):
    state = {
        "execution_route": "order_status_lookup", "entities": {"order_id": "1001"},
    }
    state.update(overrides)
    return state


def test_evaluate_eligible_order():
    eligible, reason = dq.evaluate_direct_query(base_state())
    assert eligible is True and reason == "eligible"


def test_evaluate_eligible_logistics():
    eligible, _ = dq.evaluate_direct_query(base_state(execution_route="logistics_status_lookup"))
    assert eligible is True


@pytest.mark.parametrize("overrides,expected_reason", [
    ({"execution_route": "product_knowledge"}, "route_not_supported"),
    ({"entities": {}}, "missing_order_id"),
])
def test_evaluate_rejects_with_reason(overrides, expected_reason):
    eligible, reason = dq.evaluate_direct_query(base_state(**overrides))
    assert eligible is False and reason == expected_reason


# ---------------- 模板渲染 ----------------

def test_render_order_answer_full_fields():
    text = dq.render_order_answer({
        "order_id": "1001", "status": "已发货", "product": "智能猫砂盆",
        "created_at": "2026-10-01 10:00", "amount": 599.0, "tracking_no": "SF123"})
    assert "1001" in text and "已发货" in text and "智能猫砂盆" in text
    assert "¥599.00" in text and "SF123" in text


def test_render_order_answer_missing_fields_show_placeholder():
    text = dq.render_order_answer({"order_id": "1001"})
    assert text.count("暂无") >= 3 and "物流单号" not in text


def test_render_logistics_answer():
    text = dq.render_logistics_answer({
        "tracking_no": "SF123", "status": "运输中", "current_city": "上海",
        "trace": ["已揽件", "到达上海分拨中心"]})
    assert "运输中" in text and "上海" in text and "到达上海分拨中心" in text


# ---------------- 节点（monkeypatch 引擎/注册中心） ----------------

ORDER_PAYLOAD = {
    "order_id": "1001", "status": "已发货", "product": "智能猫砂盆",
    "created_at": "2026-10-01 10:00", "amount": 599.0, "tracking_no": "SF123",
}
LOGISTICS_PAYLOAD = {
    "tracking_no": "SF123", "status": "运输中", "current_city": "上海",
    "trace": ["已揽件", "到达上海"],
}


def _tool_run(ok, payload, name, status):
    return dq.engine.ToolRun(
        tool_call_id="x", name=name, ok=ok, status=status,
        audit_id=7,
        tool_message=ToolMessage(
            content=json.dumps(payload, ensure_ascii=False),
            tool_call_id="x", name=name,
            status="success" if ok else "error"))


def _patch(monkeypatch, calls, *, order_ok=True, order_payload=None,
           logistics_ok=True, logistics_payload=None):
    async def fake_exec(tc, cid, specs, **kw):
        calls.append(tc["name"])
        if tc["name"] == "query_order":
            return _tool_run(order_ok, order_payload, "query_order",
                             "成功" if order_ok else "超时")
        return _tool_run(logistics_ok, logistics_payload, "query_logistics",
                         "成功" if logistics_ok else "失败")

    async def fake_specs():
        return []

    monkeypatch.setattr(dq.engine, "execute_tool_call", fake_exec)
    monkeypatch.setattr(dq.registry, "get_all_specs", fake_specs)


@pytest.mark.asyncio
async def test_node_order_success_single_tool_call(monkeypatch):
    calls = []
    _patch(monkeypatch, calls, order_payload=ORDER_PAYLOAD)
    out = await dq.direct_query(base_state(
        user_id="u1", conversation_id=5))
    assert calls == ["query_order"]
    assert "已发货" in out["answer"] and "1001" in out["answer"]
    assert out["direct_query_eligible"] is True
    assert out["trace"]["result"] == "answered"


@pytest.mark.asyncio
async def test_node_logistics_success_two_tool_calls(monkeypatch):
    calls = []
    _patch(monkeypatch, calls, order_payload=ORDER_PAYLOAD,
           logistics_payload=LOGISTICS_PAYLOAD)
    out = await dq.direct_query(base_state(
        execution_route="logistics_status_lookup", user_id="u1", conversation_id=5))
    assert calls == ["query_order", "query_logistics"]
    assert "运输中" in out["answer"] and "到达上海" in out["answer"]


@pytest.mark.asyncio
async def test_node_order_tool_failure_handoff(monkeypatch):
    calls = []
    _patch(monkeypatch, calls, order_ok=False, order_payload=ORDER_PAYLOAD)
    out = await dq.direct_query(base_state(user_id="u1", conversation_id=5))
    assert out["suggested_actions"][0]["type"] == "transfer_human"
    assert out["suggested_actions"][0]["reason_code"] == "order_tool_failure"


@pytest.mark.asyncio
async def test_node_foreign_order_select_order(monkeypatch):
    calls = []
    _patch(monkeypatch, calls,
           order_payload={"error": "没有找到", "code": "order_not_owned"})

    async def fake_list(uid):
        return [{"order_id": "1001", "product": "猫砂盆"}]

    monkeypatch.setattr(dq.business, "list_user_orders", fake_list)
    out = await dq.direct_query(base_state(user_id="u1", conversation_id=5))
    assert out["suggested_actions"][0]["type"] == "select_order"
    assert out["direct_query_reason"] == "order_not_owned"


@pytest.mark.asyncio
async def test_node_missing_tracking_no_handoff(monkeypatch):
    calls = []
    payload = dict(ORDER_PAYLOAD, tracking_no=None)
    _patch(monkeypatch, calls, order_payload=payload)
    out = await dq.direct_query(base_state(
        execution_route="logistics_status_lookup", user_id="u1", conversation_id=5))
    assert calls == ["query_order"]
    assert out["suggested_actions"][0]["reason_code"] == "missing_tracking_no"


@pytest.mark.asyncio
async def test_node_logistics_not_found_handoff(monkeypatch):
    calls = []
    _patch(monkeypatch, calls, order_payload=ORDER_PAYLOAD,
           logistics_payload={"error": "无轨迹", "code": "logistics_not_found"})
    out = await dq.direct_query(base_state(
        execution_route="logistics_status_lookup", user_id="u1", conversation_id=5))
    assert out["suggested_actions"][0]["reason_code"] == "logistics_not_found"


@pytest.mark.asyncio
async def test_node_ineligible_fail_closed(monkeypatch):
    # 防御性兜底：不满足条件却进入节点，fail-closed 转人工，不调引擎。
    async def fake_exec(*a, **k):
        raise AssertionError("不应调用执行引擎")
    monkeypatch.setattr(dq.engine, "execute_tool_call", fake_exec)
    out = await dq.direct_query(base_state(
        execution_route="product_knowledge", user_id="u1", conversation_id=5))
    assert out["suggested_actions"][0]["type"] == "transfer_human"
    # 顶层标记防御性兜底，原始判定原因保留在 trace 可追溯。
    assert out["direct_query_reason"] == "direct_query_ineligible"
    assert out["trace"]["reason"] == "route_not_supported"


# ---------------- 开关 ----------------

def test_is_enabled_requires_switch_and_eligibility(monkeypatch):
    monkeypatch.setattr(dq.settings, "direct_query_enabled", False)
    assert dq.is_direct_query_enabled(base_state()) is False
    monkeypatch.setattr(dq.settings, "direct_query_enabled", True)
    assert dq.is_direct_query_enabled(base_state()) is True
    assert dq.is_direct_query_enabled(base_state(entities={})) is False
