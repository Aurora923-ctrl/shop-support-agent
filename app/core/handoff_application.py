"""Transactional application service for customer to human handoff."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

import app.db.base as db
from app.config import settings
from app.core import conversation_control
from app.db.models import Conversation, HandoffAudit, HandoffTask, Message, ToolAuditLog


class HandoffError(Exception):
    def __init__(self, code: str, status: int = 409):
        super().__init__(code)
        self.code = code
        self.status = status


def _payload_hash(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


def _sync_conversation_status(conv: Conversation, mode: str) -> None:
    conv.control_mode = mode
    conv.control_version = (conv.control_version or 0) + 1
    conv.status = {
        "bot": "进行中",
        "queued": "已转人工",
        "human": "已转人工",
        "closed": "已结束",
    }[mode]


def task_view(task: HandoffTask, conv: Conversation) -> dict:
    iso = lambda value: value.isoformat() if value else None
    return {
        "id": task.id,
        "conversation_id": task.conversation_id,
        "customer_id": task.customer_id,
        "status": task.status,
        "version": task.version,
        "control_mode": conv.control_mode,
        "control_version": conv.control_version,
        "reason_code": task.reason_code,
        "assignee_id": task.assignee_id,
        "requested_at": iso(task.requested_at),
        "claimed_at": iso(task.claimed_at),
        "closed_at": iso(task.closed_at),
        "summary_status": task.summary_status,
        "context_summary": task.context_summary,
        "failure_audit_refs": task.failure_audit_refs or [],
        "context_sources": task.context_sources or [],
        "context_upto_message_id": task.context_upto_message_id,
        "summary_generation_id": task.summary_generation_id,
        "summary_upto_message_id": task.summary_upto_message_id,
        "summary_error_code": task.summary_error_code,
    }


def message_view(message: Message) -> dict:
    return {
        "id": message.id,
        "role": message.role,
        "sender_type": message.sender_type,
        "sender_user_id": message.sender_user_id,
        "content": message.content or "",
        "is_partial": bool(message.is_partial),
        "created_at": message.created_at.isoformat() if message.created_at else None,
    }


async def _owned_conversation(session, customer_id: str, conversation_id: int, *, lock=True):
    query = select(Conversation).where(
        Conversation.id == conversation_id, Conversation.user_id == customer_id
    )
    if lock:
        query = query.with_for_update()
    conv = await session.scalar(query)
    if conv is None:
        raise HandoffError("conversation_not_found", 404)
    return conv


def _audit(session, task: HandoffTask, actor_type: str, actor_id: str | None,
           action: str, from_status: str | None, to_status: str | None, detail: dict | None = None):
    session.add(HandoffAudit(
        handoff_id=task.id, actor_type=actor_type, actor_id=actor_id,
        action=action, from_status=from_status, to_status=to_status, detail=detail,
    ))


async def request_handoff(customer_id: str, conversation_id: int, reason_code: str,
                          *, audit_id: int | None = None) -> dict:
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, customer_id, conversation_id)
            task = await session.scalar(select(HandoffTask).where(
                HandoffTask.conversation_id == conversation_id).with_for_update())
            if task is not None:
                if task.customer_id != customer_id:
                    raise HandoffError("conversation_not_found", 404)
                if task.status != "cancelled":
                    return task_view(task, conv)
                if not settings.human_handoff_enabled:
                    raise HandoffError("human_handoff_disabled", 503)
                if conv.control_mode == "closed":
                    raise HandoffError("conversation_closed", 409)
                task.status = "queued"
                task.reason_code = reason_code
                task.version += 1
                task.requested_at = datetime.now(UTC).replace(tzinfo=None)
                task.assignee_id = None
                task.claimed_at = None
                _sync_conversation_status(conv, "queued")
                await conversation_control.invalidate_run(conversation_id)
                _audit(session, task, "customer", customer_id, "re_requested",
                       "cancelled", "queued", {"reason_code": reason_code})
                return task_view(task, conv)
            if not settings.human_handoff_enabled:
                raise HandoffError("human_handoff_disabled", 503)
            if conv.control_mode == "closed":
                raise HandoffError("conversation_closed", 409)
            failure_audit_refs = None
            if reason_code == "tool_failure":
                origin = await session.scalar(select(Message).where(
                    Message.conversation_id == conversation_id,
                    Message.sender_type == "customer",
                ).order_by(Message.id.desc()).limit(1))
                if origin is None:
                    raise HandoffError("tool_failure_evidence_not_found", 409)
                audit_query = select(ToolAuditLog).where(
                    ToolAuditLog.conversation_id == conversation_id,
                    ToolAuditLog.tool_name.in_(("query_order", "query_logistics")),
                    ToolAuditLog.status.in_(("失败", "超时")),
                    ToolAuditLog.created_at >= origin.created_at,
                )
                if audit_id is not None:
                    audit_query = audit_query.where(ToolAuditLog.id == audit_id)
                audits = list((await session.scalars(
                    audit_query.order_by(ToolAuditLog.id.desc()).limit(10)
                )).all())
                if not audits:
                    raise HandoffError("tool_failure_evidence_not_found", 409)
                failure_audit_refs = [f"tool_audit:{audit.id}" for audit in audits[:3]]
            task = HandoffTask(
                conversation_id=conversation_id, customer_id=customer_id,
                reason_code=reason_code, status="queued", version=0,
                requested_at=datetime.now(UTC).replace(tzinfo=None),
                summary_status="missing",
                failure_audit_refs=failure_audit_refs,
                origin_message_id=origin.id if reason_code == "tool_failure" and origin else None,
            )
            session.add(task)
            await session.flush()
            _sync_conversation_status(conv, "queued")
            await conversation_control.invalidate_run(conversation_id)
            _audit(session, task, "customer", customer_id, "requested",
                   "queued", "queued", {"reason_code": reason_code,
                                        "failure_audit_refs": failure_audit_refs})
        return task_view(task, conv)


async def get_customer_handoff(customer_id: str, conversation_id: int) -> dict | None:
    async with db.async_session() as session:
        conv = await _owned_conversation(session, customer_id, conversation_id, lock=False)
        task = await session.scalar(select(HandoffTask).where(
            HandoffTask.conversation_id == conversation_id))
        return task_view(task, conv) if task else None


async def get_customer_messages(customer_id: str, conversation_id: int,
                                after_id: int = 0, limit: int = 100) -> dict:
    async with db.async_session() as session:
        conv = await _owned_conversation(
            session, customer_id, conversation_id, lock=False,
        )
        query = select(Message).where(Message.conversation_id == conversation_id)
        if after_id:
            query = query.where(Message.id > after_id)
        messages = (await session.scalars(
            query.order_by(Message.id).limit(max(1, min(limit, 100)))
        )).all()
        task = await session.scalar(select(HandoffTask).where(
            HandoffTask.conversation_id == conversation_id))
        return {
            "items": [message_view(message) for message in messages],
            "control_mode": conv.control_mode,
            "control_version": conv.control_version,
            "handoff": task_view(task, conv) if task else None,
        }


async def cancel_handoff(customer_id: str, conversation_id: int, handoff_id: int,
                         expected_version: int) -> dict:
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, customer_id, conversation_id)
            task = await session.scalar(select(HandoffTask).where(
                HandoffTask.conversation_id == conversation_id).with_for_update())
            if task is None or task.id != handoff_id:
                raise HandoffError("handoff_not_found", 404)
            if task.status == "cancelled":
                return task_view(task, conv)
            if task.status != "queued":
                raise HandoffError("handoff_already_claimed", 409)
            if task.version != expected_version:
                raise HandoffError("stale_version", 409)
            old = task.status
            task.status = "cancelled"
            task.version += 1
            _sync_conversation_status(conv, "bot")
            await conversation_control.invalidate_run(conversation_id)
            _audit(session, task, "customer", customer_id, "cancelled", old, task.status)
        return task_view(task, conv)


async def claim_handoff(agent_id: str, handoff_id: int, expected_version: int) -> dict:
    async with db.async_session() as session:
        async with session.begin():
            task_id = await session.scalar(select(HandoffTask.conversation_id).where(
                HandoffTask.id == handoff_id))
            if task_id is None:
                raise HandoffError("handoff_not_found", 404)
            conv = await session.scalar(select(Conversation).where(
                Conversation.id == task_id).with_for_update())
            task = await session.scalar(select(HandoffTask).where(
                HandoffTask.id == handoff_id).with_for_update())
            if task is None:
                raise HandoffError("handoff_not_found", 404)
            if task.status == "assigned" and task.assignee_id == agent_id:
                return task_view(task, conv)
            if task.status != "queued":
                raise HandoffError("handoff_not_queued", 409)
            if task.version != expected_version:
                raise HandoffError("stale_version", 409)
            old = task.status
            task.status = "assigned"
            task.assignee_id = agent_id
            task.claimed_at = datetime.now(UTC).replace(tzinfo=None)
            task.version += 1
            _sync_conversation_status(conv, "human")
            _audit(session, task, "agent", agent_id, "claimed", old, task.status)
        return task_view(task, conv)


async def list_queue(agent_id: str | None = None) -> list[dict]:
    async with db.async_session() as session:
        query = select(HandoffTask, Conversation).join(
            Conversation, Conversation.id == HandoffTask.conversation_id
        )
        if agent_id is None:
            query = query.where(HandoffTask.status == "queued")
        else:
            query = query.where(
                HandoffTask.assignee_id == agent_id,
                HandoffTask.status.in_(
                    ("assigned", "resolved", "closed_unresolved", "cancelled")
                ),
            )
        rows = (await session.execute(query.order_by(HandoffTask.requested_at))).all()
        return [task_view(task, conv) for task, conv in rows]


async def get_support_handoff(agent_id: str, handoff_id: int, *,
                              after_id: int = 0, limit: int = 100
                              ) -> tuple[dict, list[dict]]:
    async with db.async_session() as session:
        row = (await session.execute(
            select(HandoffTask, Conversation).join(
                Conversation, Conversation.id == HandoffTask.conversation_id
            ).where(HandoffTask.id == handoff_id)
        )).first()
        if row is None:
            raise HandoffError("handoff_not_found", 404)
        task, conv = row
        if task.assignee_id != agent_id:
            raise HandoffError("handoff_not_assigned_to_agent", 403)
        query = select(Message).where(Message.conversation_id == task.conversation_id)
        if after_id:
            query = query.where(Message.id > after_id)
        messages = (await session.scalars(
            query.order_by(Message.id).limit(max(1, min(limit, 100)))
        )).all()
        return task_view(task, conv), [message_view(message) for message in messages]


async def generate_support_summary(agent_id: str, handoff_id: int) -> dict:
    async with db.async_session() as session:
        task = await session.scalar(select(HandoffTask).where(HandoffTask.id == handoff_id))
        if task is None:
            raise HandoffError("handoff_not_found", 404)
        if task.assignee_id != agent_id:
            raise HandoffError("handoff_not_assigned_to_agent", 403)
        if task.status not in {"assigned", "resolved", "closed_unresolved"}:
            raise HandoffError("handoff_not_claimed", 409)
    from app.core import handoff_context
    try:
        return await handoff_context.generate_summary(handoff_id)
    except Exception as exc:
        code = str(exc) or type(exc).__name__
        if code == "summary_busy":
            raise HandoffError(code, 409) from exc
        if code == "handoff_not_found":
            raise HandoffError(code, 404) from exc
        async with db.async_session() as session:
            row = (await session.execute(
                select(HandoffTask, Conversation).join(
                    Conversation, Conversation.id == HandoffTask.conversation_id
                ).where(HandoffTask.id == handoff_id)
            )).first()
        if row is None:
            raise HandoffError("handoff_not_found", 404) from exc
        task, conv = row
        result = task_view(task, conv)
        result["summary_error"] = code
        return result


async def append_customer_message(customer_id: str, conversation_id: int,
                                  client_message_id: str, content: str) -> dict:
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, customer_id, conversation_id)
            existing = await session.scalar(select(Message).where(
                Message.conversation_id == conversation_id,
                Message.sender_user_id == customer_id,
                Message.client_message_id == client_message_id,
            ))
            if existing:
                if existing.payload_hash != _payload_hash(content):
                    raise HandoffError("message_id_reused", 409)
                task = await session.scalar(select(HandoffTask).where(
                    HandoffTask.conversation_id == conversation_id))
                return {
                    "message": message_view(existing),
                    "control_mode": conv.control_mode,
                    "handoff_id": task.id if task else None,
                }
            if conv.control_mode == "closed":
                raise HandoffError("conversation_closed", 409)
            message = Message(
                conversation_id=conversation_id, role="user", sender_type="customer",
                sender_user_id=customer_id, client_message_id=client_message_id,
                payload_hash=_payload_hash(content), content=content, is_partial=False,
                created_at=datetime.now(UTC).replace(tzinfo=None),
            )
            session.add(message)
            await session.flush()
        task = await session.scalar(select(HandoffTask).where(
            HandoffTask.conversation_id == conversation_id))
        return {
            "message": message_view(message),
            "control_mode": conv.control_mode,
            "handoff_id": task.id if task else None,
        }


async def append_bot_message(customer_id: str, conversation_id: int, content: str,
                            run_id: str | None = None,
                            control_version: int | None = None) -> int:
    """Append the graph's user message while holding the conversation lock."""
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, customer_id, conversation_id)
            if conv.control_mode != "bot" or (
                control_version is not None and conv.control_version != control_version
            ):
                raise HandoffError("conversation_controlled", 409)
            message = Message(
                conversation_id=conversation_id, role="user",
                sender_type="customer", sender_user_id=customer_id,
                content=content, run_id=run_id, is_partial=False,
                created_at=datetime.now(UTC).replace(tzinfo=None),
            )
            session.add(message)
            await session.flush()
            return message.id


async def acquire_bot_resume(customer_id: str, conversation_id: int,
                             expected_control_version: int):
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, customer_id, conversation_id)
            if conv.control_mode != "bot":
                raise HandoffError("conversation_controlled", 409)
            if conv.control_version != expected_control_version:
                raise HandoffError("stale_control_version", 409)
            return await conversation_control.acquire_run(
                conversation_id, conv.control_version,
            )


async def begin_bot_turn(customer_id: str, conversation_id: int, content: str,
                         client_message_id: str) -> dict:
    """Atomically accept a bot turn and reserve its single-process run lease."""
    lease = None
    try:
        async with db.async_session() as session:
            async with session.begin():
                conv = await _owned_conversation(session, customer_id, conversation_id)
                existing = await session.scalar(select(Message).where(
                    Message.conversation_id == conversation_id,
                    Message.sender_user_id == customer_id,
                    Message.client_message_id == client_message_id,
                ))
                if existing is not None:
                    if existing.payload_hash != _payload_hash(content):
                        raise HandoffError("message_id_reused", 409)
                    return {
                        "mode": conv.control_mode,
                        "message_id": existing.id,
                        "control_version": conv.control_version,
                        "run_id": existing.run_id,
                        "created": False,
                        "duplicate": True,
                    }
                if conv.control_mode != "bot":
                    return {
                        "mode": conv.control_mode,
                        "message_id": None,
                        "control_version": conv.control_version,
                        "run_id": None,
                        "created": False,
                        "duplicate": False,
                    }
                lease = await conversation_control.acquire_run(
                    conversation_id, conv.control_version,
                )
                message = Message(
                    conversation_id=conversation_id,
                    role="user",
                    sender_type="customer",
                    sender_user_id=customer_id,
                    client_message_id=client_message_id,
                    payload_hash=_payload_hash(content),
                    content=content,
                    run_id=lease.run_id,
                    is_partial=False,
                    created_at=datetime.now(UTC).replace(tzinfo=None),
                )
                session.add(message)
                await session.flush()
                result = {
                    "mode": "bot",
                    "message_id": message.id,
                    "control_version": conv.control_version,
                    "run_id": lease.run_id,
                    "lease": lease,
                    "created": True,
                    "duplicate": False,
                }
            return result
    except Exception:
        if lease is not None:
            await conversation_control.release_run(lease)
        raise


async def get_bot_run_answer(conversation_id: int, run_id: str) -> dict | None:
    async with db.async_session() as session:
        message = await session.scalar(select(Message).where(
            Message.conversation_id == conversation_id,
            Message.run_id == run_id,
            Message.role == "assistant",
        ).order_by(Message.id.desc()).limit(1))
        return message_view(message) if message is not None else None


async def append_bot_reply(user_id: str, conversation_id: int, content: str,
                           run_id: str, control_version: int) -> int:
    """Commit an assistant answer only while its bot run still owns the turn."""
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, user_id, conversation_id)
            if conv.control_mode != "bot" or conv.control_version != control_version:
                raise HandoffError("conversation_controlled", 409)
            existing = await session.scalar(select(Message).where(
                Message.conversation_id == conversation_id,
                Message.run_id == run_id,
                Message.role == "assistant",
            ))
            if existing is not None:
                return existing.id
            message = Message(
                conversation_id=conversation_id,
                role="assistant",
                sender_type="system",
                content=content,
                run_id=run_id,
                is_partial=False,
                created_at=datetime.now(UTC).replace(tzinfo=None),
            )
            session.add(message)
            await session.flush()
            return message.id


async def append_partial_bot_reply(user_id: str, conversation_id: int, content: str,
                                   run_id: str, control_version: int) -> int | None:
    """Save visible-but-incomplete text only if control has not changed."""
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, user_id, conversation_id)
            if conv.control_mode != "bot" or conv.control_version != control_version:
                return None
            existing = await session.scalar(select(Message).where(
                Message.conversation_id == conversation_id,
                Message.run_id == run_id,
                Message.role == "assistant",
                Message.is_partial.is_(True),
            ))
            if existing is not None:
                return existing.id
            message = Message(
                conversation_id=conversation_id,
                role="assistant",
                sender_type="system",
                content=content,
                run_id=run_id,
                is_partial=True,
                created_at=datetime.now(UTC).replace(tzinfo=None),
            )
            session.add(message)
            await session.flush()
            return message.id


async def delete_bot_turn(user_id: str, conversation_id: int, message_id: int,
                          run_id: str, control_version: int) -> int:
    """Rollback only a still-owned bot user message; handoff wins the race."""
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, user_id, conversation_id)
            if conv.control_mode != "bot" or conv.control_version != control_version:
                return 0
            message = await session.scalar(select(Message).where(
                Message.id == message_id,
                Message.conversation_id == conversation_id,
                Message.run_id == run_id,
                Message.role == "user",
            ).with_for_update())
            if message is None:
                return 0
            await session.delete(message)
            return 1


async def append_controlled_customer_message(customer_id: str, conversation_id: int,
                                             client_message_id: str, content: str) -> dict:
    """Route a customer message by the current mode under the conversation lock."""
    async with db.async_session() as session:
        async with session.begin():
            conv = await _owned_conversation(session, customer_id, conversation_id)
            existing = await session.scalar(select(Message).where(
                Message.conversation_id == conversation_id,
                Message.sender_user_id == customer_id,
                Message.client_message_id == client_message_id,
            ))
            if existing:
                if existing.payload_hash != _payload_hash(content):
                    raise HandoffError("message_id_reused", 409)
                task = await session.scalar(select(HandoffTask).where(
                    HandoffTask.conversation_id == conversation_id))
                return {
                    "mode": conv.control_mode,
                    "message": message_view(existing),
                    "handoff_id": task.id if task else None,
                }
            if conv.control_mode == "closed":
                raise HandoffError("conversation_closed", 409)
            message = Message(
                conversation_id=conversation_id, role="user", sender_type="customer",
                sender_user_id=customer_id, client_message_id=client_message_id,
                payload_hash=_payload_hash(content), content=content, is_partial=False,
                created_at=datetime.now(UTC).replace(tzinfo=None),
            )
            session.add(message)
            await session.flush()
            task = await session.scalar(select(HandoffTask).where(
                HandoffTask.conversation_id == conversation_id))
            return {
                "mode": conv.control_mode,
                "message": message_view(message),
                "handoff_id": task.id if task else None,
            }


async def append_agent_message(agent_id: str, handoff_id: int, client_message_id: str,
                               content: str, expected_version: int) -> dict:
    async with db.async_session() as session:
        async with session.begin():
            conversation_id = await session.scalar(select(HandoffTask.conversation_id).where(
                HandoffTask.id == handoff_id))
            if conversation_id is None:
                raise HandoffError("handoff_not_found", 404)
            await session.scalar(select(Conversation).where(
                Conversation.id == conversation_id).with_for_update())
            task = await session.scalar(select(HandoffTask).where(
                HandoffTask.id == handoff_id).with_for_update())
            if task is None:
                raise HandoffError("handoff_not_found", 404)
            if task.assignee_id != agent_id:
                raise HandoffError("handoff_not_assigned_to_agent", 403)
            existing = await session.scalar(select(Message).where(
                Message.conversation_id == task.conversation_id,
                Message.sender_user_id == agent_id,
                Message.client_message_id == client_message_id,
            ))
            if existing:
                if existing.payload_hash != _payload_hash(content):
                    raise HandoffError("message_id_reused", 409)
                return {"message": message_view(existing), "version": task.version}
            if task.status != "assigned":
                raise HandoffError("handoff_closed", 409)
            if task.version != expected_version:
                raise HandoffError("stale_version", 409)
            message = Message(
                conversation_id=task.conversation_id, role="assistant", sender_type="agent",
                sender_user_id=agent_id, client_message_id=client_message_id,
                payload_hash=_payload_hash(content), content=content, is_partial=False,
                created_at=datetime.now(UTC).replace(tzinfo=None),
            )
            session.add(message)
            task.version += 1
            _audit(session, task, "agent", agent_id, "replied", task.status, task.status,
                   {"message_id": client_message_id})
            await session.flush()
        return {"message": message_view(message), "version": task.version}


async def close_handoff(agent_id: str, handoff_id: int, resolution_code: str,
                        resolution_note: str, expected_version: int) -> dict:
    async with db.async_session() as session:
        async with session.begin():
            conversation_id = await session.scalar(select(HandoffTask.conversation_id).where(
                HandoffTask.id == handoff_id))
            if conversation_id is None:
                raise HandoffError("handoff_not_found", 404)
            conv = await session.scalar(select(Conversation).where(
                Conversation.id == conversation_id).with_for_update())
            task = await session.scalar(select(HandoffTask).where(
                HandoffTask.id == handoff_id).with_for_update())
            if task is None:
                raise HandoffError("handoff_not_found", 404)
            if task.assignee_id != agent_id:
                raise HandoffError("handoff_not_assigned_to_agent", 403)
            close_hash = _payload_hash(resolution_code + "\n" + resolution_note)
            if task.status in {"resolved", "closed_unresolved"}:
                if task.close_payload_hash != close_hash:
                    raise HandoffError("close_payload_conflict", 409)
                return task_view(task, conv)
            if task.status != "assigned":
                raise HandoffError("handoff_closed", 409)
            if task.version != expected_version:
                raise HandoffError("stale_version", 409)
            old = task.status
            task.status = "resolved" if resolution_code == "resolved" else "closed_unresolved"
            task.resolution_code = resolution_code
            task.resolution_note = resolution_note
            task.close_payload_hash = close_hash
            task.closed_at = datetime.now(UTC).replace(tzinfo=None)
            task.version += 1
            _sync_conversation_status(conv, "closed")
            await conversation_control.invalidate_run(conversation_id)
            _audit(session, task, "agent", agent_id, "closed", old, task.status)
        return task_view(task, conv)

