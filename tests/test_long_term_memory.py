"""跨会话长期记忆单元测试：覆盖脱敏、权威红线、Pre-screen、冲突更新、
Milvus 隔离与降级、Prompt Cache 保护、工具注入与 Handoff 融合。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.config import settings
from app.core import long_term_memory, long_term_memory_vector
from app.core.handoff_context import _context_text
from app.graph import nodes


# ---------- 1. PII 脱敏 ----------

def test_redact_pii_masks_phone_id_card_bank_and_email():
    raw = "我手机号13812345678，邮箱zhangsan@example.com，身份证11010119900101123X，卡号6222021234567890123"
    cleaned = long_term_memory.redact_pii(raw)
    assert "138****5678" in cleaned
    assert "13812345678" not in cleaned
    assert "[EMAIL_REDACTED]" in cleaned
    assert "zhangsan@example.com" not in cleaned
    assert "[ID_REDACTED]" in cleaned
    assert "[CARD_REDACTED]" in cleaned


# ---------- 2. 权威事实红线 ----------

def test_authority_guard_blocks_dynamic_business_facts_but_allows_preferences():
    # 易变业务事实必须拦截
    assert long_term_memory.is_dynamic_business_fact("订单1001已发货") is True
    assert long_term_memory.is_dynamic_business_fact("商品现价299元") is True
    assert long_term_memory.is_dynamic_business_fact("剩余库存5件") is True
    assert long_term_memory.is_dynamic_business_fact("运单号 SF1234567890") is True
    assert long_term_memory.is_dynamic_business_fact("退款金额 199", memory_key="refund_amount") is True
    assert long_term_memory.is_dynamic_business_fact("任意文本", memory_key="order_status") is True

    # 稳定个人偏好与历史事件必须放行
    assert long_term_memory.is_dynamic_business_fact("预算1000元以内", memory_key="budget") is False
    assert long_term_memory.is_dynamic_business_fact("排斥索尼，戴着耳朵疼", memory_key="excluded_brand") is False
    assert long_term_memory.is_dynamic_business_fact("iPhone 用户，偏好轻便降噪耳机", memory_key="device_os") is False
    assert long_term_memory.is_dynamic_business_fact("上次反馈X1耳机左耳断连，重置后仍未解决") is False


# ---------- 3. Pre-screen 门控 ----------

def test_prescreen_filters_trivial_chitchat_and_keeps_real_signals():
    assert long_term_memory.prescreen_dialog(["你好", "在吗", "谢谢", "好的"]) is False
    assert long_term_memory.prescreen_dialog(["ok", "收到"]) is False
    assert long_term_memory.prescreen_dialog(["我是iPhone用户，预算500别推索尼"]) is True


# ---------- 4. Prompt Cache 保护：长期画像只进 _turn_context，绝不碰 SystemMessage ----------

def test_profile_injected_into_turn_context_preserves_single_system_message():
    profile = long_term_memory.format_profile_context([
        SimpleNamespace(category="shopping_preference", memory_key="budget", memory_value="1000元以内"),
        SimpleNamespace(category="constraint", memory_key="excluded_brand", memory_value="索尼"),
    ])
    assert "1000元以内" in profile
    assert "索尼" in profile

    state = {
        "messages": [HumanMessage("帮我推一款降噪耳机", id="db-1")],
        "user_memory_profile": profile,
        "summary": "早前讨论过耳机选购",
        "evidence": "",
        "summary_upto_msg_id": 0,
        "layer1_from_msg_id": 0,
    }
    msgs = nodes._agent_messages(state)
    system_msgs = [m for m in msgs if isinstance(m, SystemMessage)]
    assert len(system_msgs) == 1  # 前缀缓存核心不变量：整条消息列表只能有一条静态 SystemMessage
    turn_ctx_msg = next(m for m in msgs if getattr(m, "id", None) == nodes.TURN_CTX_ID)
    assert "客户长期画像" in turn_ctx_msg.content
    assert "1000元以内" in turn_ctx_msg.content
    assert "早前讨论过耳机选购" in turn_ctx_msg.content
    # 画像排在滚动摘要之前
    assert turn_ctx_msg.content.index("客户长期画像") < turn_ctx_msg.content.index("早前对话摘要")


# ---------- 5. 抽取流程：过滤 tool_calls、红线拦截、双写 MySQL + Milvus ----------

@pytest.mark.asyncio
async def test_extract_and_apply_filters_tools_blocks_dynamic_and_persists(monkeypatch):
    fake_result = long_term_memory.MemoryExtractionResult(
        profile_ops=[
            long_term_memory.ProfileOperation(
                operation="UPDATE",
                category="shopping_preference",
                memory_key="budget",
                memory_value="1000元以内",
                confidence=0.9,
            ),
            # 试图写入动态价格，应被权威红线拦截
            long_term_memory.ProfileOperation(
                operation="ADD",
                category="shopping_preference",
                memory_key="product_price",
                memory_value="现价99元",
                confidence=0.9,
            ),
        ],
        episodes=[
            long_term_memory.EpisodeItem(
                episode_type="aftersales",
                summary="反馈X1耳机左耳断连，联系手机13812345678",
            ),
            # 试图写入动态发货状态，应被权威红线拦截
            long_term_memory.EpisodeItem(
                episode_type="aftersales",
                summary="订单1001目前未发货",
            ),
        ],
    )

    class _FakeChain:
        async def ainvoke(self, payload):
            # tool_calls 和 ToolMessage 必须已被过滤掉
            assert "工具内部大块返回" not in payload["dialog"]
            assert "138****5678" in payload["dialog"]
            assert "13812345678" not in payload["dialog"]
            return fake_result

    monkeypatch.setattr(long_term_memory.llm, "structured", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(long_term_memory, "MEMORY_EXTRACT_PROMPT", MagicMock(__or__=lambda self, other: _FakeChain()))
    monkeypatch.setattr(long_term_memory.memory_repository, "list_active_profiles", AsyncMock(return_value=[]))

    applied_ops = []

    async def _fake_apply(**kwargs):
        applied_ops.append(kwargs)
        return {"action": "updated", "id": 1}

    created_eps = []

    async def _fake_create_ep(**kwargs):
        created_eps.append(kwargs)
        return SimpleNamespace(id=42, episode_type=kwargs["episode_type"], summary=kwargs["summary"]), True

    upserted_vectors = []

    async def _fake_upsert(**kwargs):
        upserted_vectors.append(kwargs)

    marked = []

    async def _fake_mark(ep_id, status):
        marked.append((ep_id, status))

    monkeypatch.setattr(long_term_memory.memory_repository, "apply_profile_operation", _fake_apply)
    monkeypatch.setattr(long_term_memory.memory_repository, "create_episode", _fake_create_ep)
    monkeypatch.setattr(long_term_memory.long_term_memory_vector, "upsert_episode", _fake_upsert)
    monkeypatch.setattr(long_term_memory.memory_repository, "mark_episode_vectorized", _fake_mark)

    msgs = [
        HumanMessage("我预算涨到1000了，手机号13812345678，上次耳机左耳断连"),
        AIMessage("", tool_calls=[{"id": "tc1", "name": "query_order", "args": {"order_id": "1001"}}]),
        ToolMessage("工具内部大块返回", tool_call_id="tc1", name="query_order"),
        AIMessage("好的，已收到您的需求。"),
    ]
    stats = await long_term_memory.extract_and_apply("u_1001", 99, msgs)

    assert stats["skipped"] is False
    assert stats["profile_applied"] == 1
    assert stats["profile_blocked"] == 1
    assert stats["episode_created"] == 1
    assert stats["episode_blocked"] == 1
    assert applied_ops[0]["memory_key"] == "budget"
    assert applied_ops[0]["operation"] == "UPDATE"
    assert "138****5678" in created_eps[0]["summary"]
    assert "13812345678" not in created_eps[0]["summary"]
    assert len(upserted_vectors) == 1 and upserted_vectors[0]["user_id"] == "u_1001"
    assert marked == [(42, "done")]


# ---------- 6. Milvus 租户强隔离与自动降级 MySQL ----------

def test_milvus_user_filter_requires_non_empty_and_escapes():
    with pytest.raises(ValueError):
        long_term_memory_vector._user_filter("")
    expr = long_term_memory_vector._user_filter('u_"1001"')
    assert expr == 'user_id == "u_\\"1001\\""'


@pytest.mark.asyncio
async def test_recall_user_episodes_falls_back_to_mysql_when_milvus_fails(monkeypatch):
    monkeypatch.setattr(
        long_term_memory_vector,
        "search_episodes",
        AsyncMock(side_effect=RuntimeError("milvus down")),
    )
    fallback_rows = [
        {"id": 7, "user_id": "u_1001", "episode_type": "aftersales", "summary": "耳机左耳断连", "source": "mysql_fallback"}
    ]
    mock_fb = AsyncMock(return_value=fallback_rows)
    monkeypatch.setattr(long_term_memory.memory_repository, "search_episodes_fallback", mock_fb)

    hits = await long_term_memory.recall_user_episodes("u_1001", "左耳断连")
    assert hits == fallback_rows
    mock_fb.assert_awaited_once()


# ---------- 7. 防抖调度合并 & 关闭清理 ----------

@pytest.mark.asyncio
async def test_schedule_memory_update_debounces_consecutive_turns(monkeypatch):
    monkeypatch.setattr(settings, "ltm_debounce_seconds", 0.05)
    calls = []
    upto_state = {"val": 0}

    async def _fake_get_conv(cid):
        return SimpleNamespace(id=cid, ltm_extracted_upto_msg_id=upto_state["val"])

    async def _fake_list_msgs(cid):
        return [
            SimpleNamespace(id=1, role="user", content="我以后只要黑色款式，预算800以内", tool_calls=None),
            SimpleNamespace(id=2, role="assistant", content="好的，已记下", tool_calls=None),
        ]

    async def _fake_extract(uid, cid, msgs):
        calls.append((uid, cid, [m.id for m in msgs]))
        return {"skipped": False}

    async def _fake_update_upto(cid, msg_id):
        upto_state["val"] = msg_id

    monkeypatch.setattr(long_term_memory.repository, "get_conversation", _fake_get_conv)
    monkeypatch.setattr(long_term_memory.repository, "list_dialog_messages", _fake_list_msgs)
    monkeypatch.setattr(long_term_memory.repository, "update_ltm_extracted_upto", _fake_update_upto)
    monkeypatch.setattr(long_term_memory, "extract_and_apply", _fake_extract)

    long_term_memory.schedule_memory_update("u_debounce", 101)
    long_term_memory.schedule_memory_update("u_debounce", 101)
    long_term_memory.schedule_memory_update("u_debounce", 101)
    await asyncio.sleep(0.12)

    assert calls == [("u_debounce", 101, [1, 2])]  # 连续 3 次调度合并为 1 次提取
    assert upto_state["val"] == 2

    # 再次调度但没有新消息（id <= 2）时，水位线拦截，不再重复调 extract_and_apply
    long_term_memory.schedule_memory_update("u_debounce", 101)
    await asyncio.sleep(0.12)
    assert len(calls) == 1
    await long_term_memory.shutdown()


# ---------- 8. 内置工具注册与 Handoff 文本融合 ----------

def test_recall_user_history_tool_is_registered_readonly_with_injected_user_id():
    from app.tools import registry

    spec = registry.get_builtin_spec("recall_user_history")
    assert spec is not None
    assert spec.permission == "read"
    assert spec.inject_user_id is True
    # 模型可见 schema 中不能暴露 user_id（防模型伪造查他人记忆）
    props = (spec.json_schema.get("properties") or {})
    assert "query" in props
    assert "user_id" not in props


def test_handoff_context_text_includes_long_term_memory_with_source_ids():
    ctx = {
        "reason_code": "complaint",
        "messages": [{"source_id": "message:1", "sender_type": "customer", "content": "我要转人工"}],
        "tool_audits": [],
        "authorizations": [],
        "cart_draft": None,
        "user_memory_profiles": [
            {"source_id": "user_memory_profile:11", "category": "constraint", "memory_key": "excluded_brand", "memory_value": "索尼"}
        ],
        "user_memory_episodes": [
            {"source_id": "user_memory_episode:22", "episode_type": "aftersales", "summary": "上次X1耳机左耳断连重置无效"}
        ],
    }
    text = _context_text(ctx)
    assert "[user_memory_profile:11]" in text
    assert "excluded_brand=索尼" in text
    assert "[user_memory_episode:22]" in text
    assert "左耳断连重置无效" in text


# ---------- 9. 真实 MySQL 集成测试：冲突消解（ADD/UPDATE/INVALIDATE）、幂等、租户隔离 ----------

@pytest.mark.asyncio
async def test_mysql_profile_conflict_resolution_and_tenant_isolation(
    db_session_factory, db_clean
):
    from sqlalchemy import select
    from app.db import memory_repository
    from app.db.models import User, UserMemoryProfile

    async with db_session_factory() as session:
        session.add(User(id="u2", username="u2", password_hash="test", role="customer"))
        await session.commit()

    # 1) ADD
    r1 = await memory_repository.apply_profile_operation(
        user_id="u1",
        operation="ADD",
        category="shopping_preference",
        memory_key="budget",
        memory_value="500左右",
        confidence=0.85,
        source_conversation_id=10,
    )
    assert r1["action"] == "added" and r1["version"] == 1

    # 2) 重复 ADD 幂等
    r_dup = await memory_repository.apply_profile_operation(
        user_id="u1",
        operation="ADD",
        category="shopping_preference",
        memory_key="budget",
        memory_value="500左右",
    )
    assert r_dup["action"] == "noop"

    # 3) UPDATE 冲突覆盖：旧记录 superseded + superseded_by 指向新记录，版本升为 2
    r2 = await memory_repository.apply_profile_operation(
        user_id="u1",
        operation="UPDATE",
        category="shopping_preference",
        memory_key="budget",
        memory_value="1000以内",
        confidence=0.92,
        source_conversation_id=11,
    )
    assert r2["action"] == "updated" and r2["version"] == 2
    assert r1["id"] in r2["superseded_ids"]

    active_u1 = await memory_repository.list_active_profiles("u1")
    assert len(active_u1) == 1
    assert active_u1[0].memory_value == "1000以内"

    # 租户隔离：u2 绝对看不到 u1 的画像
    assert await memory_repository.list_active_profiles("u2") == []

    # 核对审计链：旧记录保留在库中且状态为 superseded
    async with db_session_factory() as session:
        old_row = await session.scalar(
            select(UserMemoryProfile).where(UserMemoryProfile.id == r1["id"])
        )
        assert old_row is not None
        assert old_row.status == "superseded"
        assert old_row.superseded_by == r2["id"]

    # 4) INVALIDATE：用户明确取消偏好
    r3 = await memory_repository.apply_profile_operation(
        user_id="u1",
        operation="INVALIDATE",
        category="shopping_preference",
        memory_key="budget",
    )
    assert r3["action"] == "invalidated"
    assert await memory_repository.list_active_profiles("u1") == []

    # 5) 情节记忆幂等 + MySQL 降级检索租户隔离
    ep1, created1 = await memory_repository.create_episode(
        user_id="u1",
        conversation_id=11,
        episode_type="aftersales",
        summary="X1耳机左耳断连，重置后仍未解决",
    )
    ep1_dup, created_dup = await memory_repository.create_episode(
        user_id="u1",
        conversation_id=11,
        episode_type="aftersales",
        summary="X1耳机左耳断连，重置后仍未解决",
    )
    assert created1 is True and created_dup is False and ep1.id == ep1_dup.id

    u1_hits = await memory_repository.search_episodes_fallback("u1", "左耳断连")
    u2_hits = await memory_repository.search_episodes_fallback("u2", "左耳断连")
    assert len(u1_hits) == 1 and "左耳断连" in u1_hits[0]["summary"]
    assert u2_hits == []

    # 6) 会话增量水位线单调推进（防重复抽取）
    from app.db import repository
    cid = await repository.create_conversation("u1")
    await repository.update_ltm_extracted_upto(cid, 10)
    await repository.update_ltm_extracted_upto(cid, 6)  # 不回退
    conv = await repository.get_conversation(cid)
    assert conv is not None and conv.ltm_extracted_upto_msg_id == 10


# ---------- 10. 售前导购推荐链路消费 user_memory_profile ----------

@pytest.mark.asyncio
async def test_presales_recommendation_passes_user_memory_profile(monkeypatch):
    from app.graph import presales_flow

    captured = {}

    async def _fake_model(inputs: dict):
        captured.update(inputs)
        return presales_flow._RecommendationPlan(
            recommendations=[
                presales_flow._RecommendationChoice(
                    product_id="P001",
                    reason_codes=["top_ranked"],
                )
            ]
        )

    monkeypatch.setattr(presales_flow, "_call_recommendation_model", _fake_model)
    candidates = [
        {
            "product_id": "P001",
            "product_name": "喵喵降噪耳机",
            "spec": "标准版",
            "price": 699.0,
            "stock": 20,
            "warranty_months": 12,
        }
    ]
    state = {
        "resolved_query": "预算1000推荐一款耳机",
        "entities": {},
        "user_memory_profile": "## 客户长期画像\n- [明确禁忌/约束] excluded_brand: 索尼",
    }
    text = await presales_flow._generate_recommendation(state, candidates)
    assert "P001" in text
    assert "user_memory_profile" in captured
    assert "索尼" in captured["user_memory_profile"]


# ---------- 11. 售前确定性重排禁忌降权（本轮显式要求优先） ----------

def test_presales_rank_candidates_penalizes_profile_constraint_unless_explicitly_requested():
    from app.graph import presales_flow

    candidates = [
        {"product_id": "P_SONY", "product_name": "索尼 WH-1000 降噪耳机", "spec": "标准版", "price": 500.0, "stock": 50, "warranty_months": 24},
        {"product_id": "P_MEW", "product_name": "喵喵降噪耳机", "spec": "标准版", "price": 520.0, "stock": 50, "warranty_months": 12},
    ]
    profile = "## 客户长期画像\n- [明确禁忌/约束] excluded_brand: 索尼"

    # 未提索尼时：虽然索尼更便宜保修更长，但命中长期禁忌被降权
    ranked, scores = presales_flow.rank_candidates(
        {"resolved_query": "推荐一款降噪耳机", "entities": {}, "user_memory_profile": profile},
        candidates,
    )
    assert ranked[0]["product_id"] == "P_MEW"
    sony_score = next(s for s in scores if s["product_id"] == "P_SONY")
    assert sony_score["constraint_penalty"] > 0

    # 本轮用户明确要求“看看索尼”时：以本轮为准，不再降权
    ranked2, scores2 = presales_flow.rank_candidates(
        {"resolved_query": "我就想看看索尼耳机", "entities": {}, "user_memory_profile": profile},
        candidates,
    )
    assert ranked2[0]["product_id"] == "P_SONY"
    sony_score2 = next(s for s in scores2 if s["product_id"] == "P_SONY")
    assert sony_score2["constraint_penalty"] == 0.0


# ---------- 12. 售后诊断接入跨会话情节记忆 ----------

@pytest.mark.asyncio
async def test_diagnosis_decide_loads_cross_session_aftersales_episodes(monkeypatch):
    from app.graph import diagnosis_flow

    monkeypatch.setattr(diagnosis_flow.planner, "gather_evidence", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        long_term_memory,
        "recall_user_episodes",
        AsyncMock(return_value=[
            {"episode_type": "aftersales", "summary": "上次X1耳机左耳断连，已试过重置无效"},
            {"episode_type": "presales", "summary": "咨询过猫粮"},  # 非售后情节应被忽略
        ]),
    )

    seen_notes = []

    async def _fake_decide(**kwargs):
        seen_notes.extend(kwargs["evidence_notes"])
        return SimpleNamespace(
            feedback="initial",
            chosen_step_ids=[],
            proposed_action="none",
            ask_user="",
            reply_text="已了解您之前的排查记录。",
            symptom_summary="左耳断连",
        )

    monkeypatch.setattr(diagnosis_flow.planner, "decide", _fake_decide)

    state = {
        "user_id": "u1",
        "conversation_id": 50,
        "messages": [HumanMessage("耳机左耳又断连了")],
        "diagnostic_case": {
            "order_id": "1001",
            "product_name": "X1蓝牙耳机",
            "facts": {"order_id": "1001", "product_name": "X1蓝牙耳机"},
            "evidence_gathered": False,
            "step_attempts": [],
        },
        "diagnostic_decision": {},
    }
    await diagnosis_flow.decide_diagnosis(state)
    assert any("上次X1耳机左耳断连" in n for n in seen_notes)
    assert not any("猫粮" in n for n in seen_notes)


# ---------- 13. Milvus 失败补偿重试 & 用户自管理软删（真实 MySQL） ----------

@pytest.mark.asyncio
async def test_mysql_user_self_delete_and_vector_retry_compensation(
    db_session_factory, db_clean, monkeypatch
):
    from app.db import memory_repository
    from app.db.models import User

    async with db_session_factory() as session:
        session.add(User(id="u2", username="u2", password_hash="test", role="customer"))
        await session.commit()

    p = await memory_repository.apply_profile_operation(
        user_id="u1",
        operation="ADD",
        category="constraint",
        memory_key="excluded_brand",
        memory_value="索尼",
    )
    # 跨租户删除必须被拒绝
    assert await memory_repository.invalidate_profile_by_id("u2", p["id"]) is False
    # 本人删除成功
    assert await memory_repository.invalidate_profile_by_id("u1", p["id"]) is True
    assert await memory_repository.list_active_profiles("u1") == []

    # 模拟一条 Milvus 写入失败的情节，验证补偿重试
    ep, created = await memory_repository.create_episode(
        user_id="u1",
        conversation_id=88,
        episode_type="aftersales",
        summary="喂食器卡粮，已清理传感器仍报错",
    )
    assert created is True
    await memory_repository.mark_episode_vectorized(ep.id, "failed")

    upserted = []

    async def _fake_upsert(**kwargs):
        upserted.append(kwargs["episode_id"])

    monkeypatch.setattr(long_term_memory_vector, "upsert_episode", _fake_upsert)
    stats = await long_term_memory.retry_failed_episode_vectors(limit=10)
    assert stats == {"processed": 1, "succeeded": 1, "failed": 0}
    assert upserted == [ep.id]
    assert await memory_repository.list_unvectorized_episodes() == []

    # 情节本人软删 + 跨租户拒绝
    assert await memory_repository.invalidate_episode_by_id("u2", ep.id) is False
    assert await memory_repository.invalidate_episode_by_id("u1", ep.id) is True
    assert await memory_repository.list_recent_episodes("u1") == []


