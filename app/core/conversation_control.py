"""Small control-plane helpers shared by HTTP and graph entry points."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from dataclasses import field
from uuid import uuid4

from sqlalchemy import select

import app.db.base as db
from app.db.models import Conversation


class RunInvalidated(Exception):
    """Raised when a bot run no longer owns the conversation."""


@dataclass
class RunLease:
    conversation_id: int
    run_id: str
    control_version: int
    invalidated: bool = False
    invalidated_event: asyncio.Event = field(default_factory=asyncio.Event)


_run_lock = asyncio.Lock()
_active_runs: dict[int, RunLease] = {}


async def acquire_run(conversation_id: int, control_version: int) -> RunLease:
    async with _run_lock:
        current = _active_runs.get(conversation_id)
        if current is not None and not current.invalidated:
            raise ConversationControlError("conversation_busy", 409)
        lease = RunLease(conversation_id, uuid4().hex, control_version)
        _active_runs[conversation_id] = lease
        return lease


async def invalidate_run(conversation_id: int) -> None:
    async with _run_lock:
        lease = _active_runs.get(conversation_id)
        if lease is not None:
            lease.invalidated = True
            lease.invalidated_event.set()


async def is_run_valid(lease: RunLease) -> bool:
    async with _run_lock:
        return not lease.invalidated and _active_runs.get(lease.conversation_id) is lease


async def get_active_run(conversation_id: int) -> RunLease | None:
    async with _run_lock:
        return _active_runs.get(conversation_id)


async def require_run(lease: RunLease) -> None:
    if not await is_run_valid(lease):
        raise RunInvalidated(lease.run_id)


async def release_run(lease: RunLease | None) -> None:
    if lease is None:
        return
    async with _run_lock:
        if _active_runs.get(lease.conversation_id) is lease:
            del _active_runs[lease.conversation_id]


class ConversationControlError(Exception):
    def __init__(self, code: str, status: int = 409):
        super().__init__(code)
        self.code = code
        self.status = status


async def owned(user_id: str, conversation_id: int) -> Conversation:
    async with db.async_session() as session:
        conv = await session.scalar(select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        ))
        if conv is None:
            raise ConversationControlError("conversation_not_found", 404)
        return conv


async def require_bot(user_id: str, conversation_id: int) -> Conversation:
    conv = await owned(user_id, conversation_id)
    if conv.control_mode != "bot":
        raise ConversationControlError(
            "conversation_controlled",
            409,
        )
    return conv
