"""Text-to-SQL 的上下文边界和一次澄清出口。"""
import pytest
from langchain_core.messages import HumanMessage
from app.graph import presales_flow as ps


def _state(**overrides):
    state = {"resolved_query": "预算800以内的猫砂盆", "execution_route": "product_recommendation",
             "presales_flow_status": "idle", "presales_query_context": []}
    state.update(overrides)
    return state


@pytest.mark.parametrize("text", ["跳过", "随便", "都行", "直接推荐", "不用问"])
def test_skip_patterns(text):
    assert ps.is_clarify_skip(text)


@pytest.mark.parametrize("text", ["算了", "不用了", "取消"])
def test_cancel_patterns(text):
    assert ps.is_clarify_cancel(text)


@pytest.mark.asyncio
async def test_context_uses_original_user_text():
    state = _state(resolved_query="系统改写后的文本",
                   messages=[HumanMessage("预算800以内，必须有夜视")])
    out = await ps.prepare_presales_query(state)
    assert out["presales_query_context"] == ["预算800以内，必须有夜视"]


@pytest.mark.asyncio
async def test_context_preserves_turn_order_and_bounds_history():
    out = await ps.prepare_presales_query(_state(
        resolved_query="标准装", presales_query_context=["找猫砂盆", "预算800以内"]))
    assert out["presales_query_context"] == ["找猫砂盆", "预算800以内", "标准装"]


@pytest.mark.asyncio
async def test_oversized_context_requires_restatement():
    out = await ps.prepare_presales_query(_state(
        resolved_query="继续", presales_query_context=["条件" * 3200]))
    assert out["presales_parse_status"] == "needs_clarification"
    assert out["presales_sql_status"] == "needs_clarification"


@pytest.mark.asyncio
async def test_cancel_while_awaiting_preferences():
    out = await ps.prepare_presales_query(_state(
        resolved_query="算了", presales_flow_status="awaiting_preferences",
        presales_query_context=["找猫砂盆"]))
    assert out["presales_flow_status"] == "cancelled"


@pytest.mark.asyncio
async def test_awaiting_preferences_preserves_clarify_count():
    out = await ps.prepare_presales_query(_state(
        resolved_query="500以内", presales_flow_status="awaiting_preferences",
        presales_clarify_count=1, presales_query_context=["找猫砂盆"]))
    assert "presales_clarify_count" not in out


@pytest.mark.asyncio
async def test_clarification_reply_is_bounded():
    out = await ps.presales_clarify_reply(_state(presales_clarify_count=0))
    assert out["presales_flow_status"] == "awaiting_preferences"
    assert out["presales_clarify_count"] == 1
