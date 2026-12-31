import asyncio

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repository as repo
from app.db.models import Conversation, Ticket


async def test_create_and_get_conversation(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    conv = await repo.get_conversation(cid)
    assert conv is not None and conv.user_id == "u1"
    assert await repo.get_conversation(999999) is None


async def test_append_and_list_messages_in_order(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    await repo.append_message(cid, "user", content="订单 1001 到哪了")
    await repo.append_message(cid, "assistant", tool_calls=[{"name": "query_logistics", "args": {"order_id": "1001"}, "id": "c1"}])
    await repo.append_message(cid, "tool", content='{"status":"运输中"}', tool_call_id="c1")
    msgs = await repo.list_messages(cid)
    assert [m.role for m in msgs] == ["user", "assistant", "tool"]
    assert msgs[2].tool_call_id == "c1"


async def test_partial_assistant_message_is_persisted_as_incomplete(
        db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    await repo.append_message(
        cid, "assistant", content="半截答复", is_partial=True)

    msgs = await repo.list_dialog_messages(cid)
    assert len(msgs) == 1
    assert msgs[0].content == "半截答复"
    assert msgs[0].is_partial is True


async def test_create_ticket_writes_without_claiming_conversation(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    no = await repo.create_ticket(cid, "要退货", "售后")
    assert no.startswith("T")
    async with db_session_factory() as s:
        t = await s.get(Ticket, no)
        assert t.ticket_type == "售后" and t.status == "待处理"
        conv = await s.get(Conversation, cid)
        assert conv.status == "进行中"
        assert conv.control_mode == "bot"


async def test_create_ticket_rejects_missing_conversation(db_session_factory, db_clean):
    try:
        await repo.create_ticket(999999, "商品损坏", "售后")
    except ValueError as exc:
        assert "会话不存在" in str(exc)
    else:
        raise AssertionError("不存在的会话不能创建工单")


async def test_create_ticket_reuses_existing_ticket_for_idempotency_key(
        db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    first = await repo.create_ticket(cid, "商品损坏", "售后", idempotency_key="agent-turn:1:10")
    repeated = await repo.create_ticket(cid, "商品损坏", "售后", idempotency_key="agent-turn:1:10")

    assert repeated == first
    async with db_session_factory() as s:
        tickets = list((await s.scalars(
            select(Ticket).where(Ticket.idempotency_key == "agent-turn:1:10")
        )).all())
    assert len(tickets) == 1


async def test_create_ticket_concurrent_duplicate_returns_same_ticket(
        db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    key = "agent-turn:1:concurrent"
    first, second = await asyncio.gather(
        repo.create_ticket(cid, "商品损坏", "售后", idempotency_key=key),
        repo.create_ticket(cid, "商品损坏", "售后", idempotency_key=key),
    )

    assert first == second
    async with db_session_factory() as s:
        tickets = list((await s.scalars(
            select(Ticket).where(Ticket.idempotency_key == key)
        )).all())
    assert len(tickets) == 1


async def test_create_ticket_different_idempotency_keys_create_distinct_tickets(
        db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    first = await repo.create_ticket(cid, "商品损坏", "售后", idempotency_key="turn-1")
    second = await repo.create_ticket(cid, "商品损坏", "售后", idempotency_key="turn-2")

    assert first != second


async def test_create_ticket_rejects_idempotency_key_reused_for_different_payload(
        db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    await repo.create_ticket(cid, "商品损坏", "售后", idempotency_key="turn-reused")

    try:
        await repo.create_ticket(cid, "改成退款", "退款", idempotency_key="turn-reused")
    except ValueError as exc:
        assert "幂等键" in str(exc)
    else:
        raise AssertionError("相同幂等键不能绑定不同建单内容")


async def test_ticket_payload_and_confirmed_material_snapshot_commit_together(
        db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    snapshot = {
        "ticket_type": "售后", "description": "商品损坏",
        "origin_message_id": 91, "issue_index": 0,
    }
    ticket_no = await repo.create_ticket(
        cid, "商品损坏", "售后", "ticket-snapshot-1", snapshot,
        user_id="u1", expected_control_version=0,
    )
    async with db_session_factory() as s:
        ticket = await s.get(Ticket, ticket_no)
    assert ticket.material_snapshot == snapshot
    assert len(ticket.payload_hash) == 64


async def test_ticket_commit_ack_loss_recovers_original_ticket_by_key(
        db_session_factory, db_clean, monkeypatch):
    cid = await repo.create_conversation("u1")
    original_commit = AsyncSession.commit
    raised = False

    async def commit_then_lose_ack(session):
        nonlocal raised
        await original_commit(session)
        if not raised:
            raised = True
            raise SQLAlchemyError("commit response lost")

    monkeypatch.setattr(AsyncSession, "commit", commit_then_lose_ack)
    first = await repo.create_ticket(
        cid, "商品损坏", "售后", "ticket-unknown-commit",
        {"ticket_type": "售后", "description": "商品损坏",
         "origin_message_id": 92, "issue_index": 0},
        user_id="u1", expected_control_version=0,
    )
    replay = await repo.create_ticket(
        cid, "商品损坏", "售后", "ticket-unknown-commit",
        {"ticket_type": "售后", "description": "商品损坏",
         "origin_message_id": 92, "issue_index": 0},
        user_id="u1", expected_control_version=0,
    )
    assert replay == first
    async with db_session_factory() as s:
        rows = list((await s.scalars(select(Ticket).where(
            Ticket.idempotency_key == "ticket-unknown-commit"))).all())
    assert len(rows) == 1


async def test_ticket_write_rechecks_owner_and_control_version(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    for user_id, version in (("someone-else", 0), ("u1", 7)):
        try:
            await repo.create_ticket(
                cid, "商品损坏", "售后", f"ticket-denied-{user_id}-{version}",
                user_id=user_id, expected_control_version=version,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("会话归属或控制版本不符时必须拒绝建单")


# ---- 会话上下文管理 ----


async def test_conversation_summary_roundtrip(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    conv = await repo.get_conversation(cid)
    assert conv.summary is None and conv.summary_upto_msg_id is None   # 新会话两字段为空
    await repo.update_conversation_summary(cid, "用户问过订单1001的物流", 5)
    conv = await repo.get_conversation(cid)
    assert conv.summary == "用户问过订单1001的物流"
    assert conv.summary_upto_msg_id == 5


async def test_count_messages_after(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    ids = [await repo.append_message(cid, "user", content=f"q{i}") for i in range(4)]
    assert await repo.count_messages_after(cid, None) == 4      # 边界空=数全量
    assert await repo.count_messages_after(cid, ids[1]) == 2
    assert await repo.count_messages_after(cid, ids[3]) == 0


async def test_list_dialog_messages_filters_tool_rows(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    await repo.append_message(cid, "user", content="订单1001到哪了")
    await repo.append_message(cid, "tool", content='{"s":1}', tool_call_id="c1")
    await repo.append_message(cid, "assistant", content="在路上")
    msgs = await repo.list_dialog_messages(cid)
    assert [m.role for m in msgs] == ["user", "assistant"]      # tool 行过滤,id 升序


async def test_list_conversations_desc_preview_and_summary_flag(db_session_factory, db_clean):
    c1 = await repo.create_conversation("u1")
    await repo.append_message(c1, "user", content="订单1001到哪了,我着急要")
    c2 = await repo.create_conversation("u1")
    await repo.create_conversation("someone-else")     # 别人的会话不可见
    await repo.update_conversation_summary(c1, "用户问过订单1001", 1)

    items = await repo.list_conversations("u1")
    assert [it["id"] for it in items] == [c2, c1]      # 新会话在前
    assert items[1]["preview"].startswith("订单1001")
    assert items[0]["preview"] == "(空会话)"
    assert [it["has_summary"] for it in items] == [False, True]
