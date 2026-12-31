import asyncio

import pytest
from sqlalchemy import select

from app.core import handoff_application as handoff
from app.db import repository
from app.db.models import Conversation, HandoffTask, Message, ToolAuditLog, User


@pytest.mark.asyncio
async def test_handoff_lifecycle_is_idempotent_and_separates_ticket_state(
    db_session_factory, db_clean
):
    async with db_session_factory() as session:
        session.add(User(
            id="support-1", username="support-1", password_hash="test", role="support",
        ))
        await session.commit()

    from app.db import repository
    conversation_id = await repository.create_conversation("u1")

    queued = await handoff.request_handoff("u1", conversation_id, "user_request")
    assert queued["status"] == "queued"
    assert queued["control_mode"] == "queued"

    repeated = await handoff.request_handoff("u1", conversation_id, "user_request")
    assert repeated["id"] == queued["id"]
    assert repeated["version"] == queued["version"]

    claimed = await handoff.claim_handoff("support-1", queued["id"], queued["version"])
    assert claimed["status"] == "assigned"
    assert claimed["control_mode"] == "human"
    assert claimed["assignee_id"] == "support-1"

    sent = await handoff.append_agent_message(
        "support-1", queued["id"], "agent-msg-1", "我来帮您查询。", claimed["version"]
    )
    repeated_message = await handoff.append_agent_message(
        "support-1", queued["id"], "agent-msg-1", "我来帮您查询。", claimed["version"]
    )
    assert sent["message"]["id"] == repeated_message["message"]["id"]

    closed = await handoff.close_handoff(
        "support-1", queued["id"], "resolved", "已协助用户完成查询",
        sent["version"],
    )
    assert closed["status"] == "resolved"
    assert closed["control_mode"] == "closed"

    async with db_session_factory() as session:
        conv = await session.get(Conversation, conversation_id)
        task = await session.scalar(select(HandoffTask).where(
            HandoffTask.conversation_id == conversation_id
        ))
        assert conv.status == "已结束"
        assert task.status == "resolved"

    repeated_closed = await handoff.request_handoff("u1", conversation_id, "user_request")
    assert repeated_closed["id"] == queued["id"]
    assert repeated_closed["status"] == "resolved"


@pytest.mark.asyncio
async def test_tool_failure_handoff_requires_server_side_audit_reference(
    db_session_factory, db_clean
):
    from datetime import UTC, datetime

    conversation_id = await repository.create_conversation("u1")
    async with db_session_factory() as session:
        message = Message(
            conversation_id=conversation_id, role="user", sender_type="customer",
            sender_user_id="u1", content="订单物流查不到", created_at=datetime.now(UTC).replace(tzinfo=None),
        )
        session.add(message)
        await session.flush()
        audit = ToolAuditLog(
            conversation_id=conversation_id, tool_call_id="call-1",
            tool_name="query_logistics", tool_source="mcp",
            status="超时", retry_count=2, created_at=datetime.now(UTC).replace(tzinfo=None),
        )
        session.add(audit)
        await session.commit()
        audit_id = audit.id

    task = await handoff.request_handoff(
        "u1", conversation_id, "tool_failure", audit_id=audit_id,
    )
    assert task["reason_code"] == "tool_failure"
    assert task["failure_audit_refs"] == [f"tool_audit:{audit_id}"]


@pytest.mark.asyncio
async def test_summary_failure_is_degraded_and_retryable(
    db_session_factory, db_clean, monkeypatch
):
    conversation_id = await repository.create_conversation("u1")
    queued = await handoff.request_handoff("u1", conversation_id, "user_request")
    await handoff.claim_handoff("support-1", queued["id"], queued["version"])

    def fail_summary(*args, **kwargs):
        raise RuntimeError("provider_down")

    monkeypatch.setattr("app.core.handoff_context.llm.structured", fail_summary)
    result = await handoff.generate_support_summary("support-1", queued["id"])
    assert result["summary_status"] == "failed"
    assert result["summary_error_code"] == "provider_down"

    sent = await handoff.append_agent_message(
        "support-1", queued["id"], "after-summary-failure", "仍可人工处理", 1,
    )
    assert sent["message"]["sender_type"] == "agent"


@pytest.mark.asyncio
async def test_mysql_concurrent_request_and_claim_have_single_winner(
    db_session_factory, db_clean
):
    async with db_session_factory() as session:
        session.add(User(
            id="support-2", username="support-2", password_hash="test", role="support",
        ))
        await session.commit()

    conversation_id = await repository.create_conversation("u1")
    requested = await asyncio.gather(
        handoff.request_handoff("u1", conversation_id, "user_request"),
        handoff.request_handoff("u1", conversation_id, "user_request"),
    )
    assert requested[0]["id"] == requested[1]["id"]

    task_id = requested[0]["id"]
    claimed = await asyncio.gather(
        handoff.claim_handoff("support-1", task_id, requested[0]["version"]),
        handoff.claim_handoff("support-2", task_id, requested[0]["version"]),
        return_exceptions=True,
    )
    winners = [item for item in claimed if isinstance(item, dict) and item["status"] == "assigned"]
    conflicts = [item for item in claimed if isinstance(item, handoff.HandoffError)]
    assert len(winners) == 1
    assert len(conflicts) == 1


@pytest.mark.asyncio
async def test_cancel_handoff_returns_to_bot_and_allows_rerequest(
    db_session_factory, db_clean
):
    conversation_id = await repository.create_conversation("u1")
    queued = await handoff.request_handoff("u1", conversation_id, "user_request")
    assert queued["control_mode"] == "queued"

    cancelled = await handoff.cancel_handoff(
        "u1", conversation_id, queued["id"], queued["version"]
    )
    assert cancelled["status"] == "cancelled"
    assert cancelled["control_mode"] == "bot"

    requeued = await handoff.request_handoff("u1", conversation_id, "user_request")
    assert requeued["id"] == queued["id"]
    assert requeued["status"] == "queued"
    assert requeued["control_mode"] == "queued"
