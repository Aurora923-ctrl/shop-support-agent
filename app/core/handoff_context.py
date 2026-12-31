"""Build and summarize the evidence handed from the bot to a support agent."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlalchemy import select

import app.db.base as db
from app.config import settings
from app.core import llm
from app.core.prompts import HANDOFF_SUMMARY_PROMPT
from app.db import memory_repository
from app.db.models import (
    CartDraft,
    CartItem,
    Conversation,
    HandoffTask,
    Message,
    RefundAuthorization,
    ToolAuditLog,
)

logger = logging.getLogger(__name__)
_summary_locks: dict[int, asyncio.Lock] = {}


class HandoffSummary(BaseModel):
    request: str = Field(default="", description="客户核心诉求")
    actions: list[str] = Field(default_factory=list, description="已经执行的操作")
    verified_facts: list[str] = Field(default_factory=list, description="已核实事实")
    failures_or_unknowns: list[str] = Field(default_factory=list, description="失败或未知")
    next_steps: list[str] = Field(default_factory=list, description="待人工处理事项")
    source_ids: list[str] = Field(default_factory=list, description="每条内容使用的来源 ID")


def _source_message(message: Message) -> str:
    return f"message:{message.id}"


def _source_audit(audit: ToolAuditLog) -> str:
    return f"tool_audit:{audit.id}"


async def build_context(handoff_id: int) -> dict:
    """Return authoritative handoff material; sources are never accepted from clients."""
    async with db.async_session() as session:
        task = await session.scalar(select(HandoffTask).where(HandoffTask.id == handoff_id))
        if task is None:
            raise ValueError("handoff_not_found")
        conversation = await session.get(Conversation, task.conversation_id)
        messages = list((await session.scalars(
            select(Message)
            .where(Message.conversation_id == task.conversation_id)
            .order_by(Message.id)
        )).all())
        audits = list((await session.scalars(
            select(ToolAuditLog)
            .where(ToolAuditLog.conversation_id == task.conversation_id)
            .order_by(ToolAuditLog.id)
        )).all())
        auths = list((await session.scalars(
            select(RefundAuthorization)
            .where(
                RefundAuthorization.conversation_id == task.conversation_id,
                RefundAuthorization.user_id == task.customer_id,
            )
            .order_by(RefundAuthorization.id)
        )).all())
        cart = await session.scalar(
            select(CartDraft)
            .where(
                CartDraft.user_id == task.customer_id,
                CartDraft.status == "draft",
            )
            .order_by(CartDraft.cart_id.desc())
        )
        cart_rows = list((await session.scalars(
            select(CartItem)
            .where(CartItem.cart_id == cart.cart_id)
            .order_by(CartItem.id)
        )).all()) if cart is not None else []

    message_items = [
        {
            "source_id": _source_message(message),
            "sender_type": message.sender_type,
            "content": message.content or "",
            "created_at": message.created_at.isoformat() if message.created_at else None,
        }
        for message in messages
        if message.content
    ]
    audit_items = [
        {
            "source_id": _source_audit(audit),
            "tool_name": audit.tool_name,
            "status": audit.status,
            "retry_count": audit.retry_count,
            "result_summary": audit.result_summary,
            "error_message": audit.error_message,
            "created_at": audit.created_at.isoformat() if audit.created_at else None,
        }
        for audit in audits
    ]
    authorization_items = [
        {
            "source_id": f"authorization:{auth.id}",
            "order_id": auth.order_id,
            "case_id": auth.case_id,
            "purpose": auth.purpose,
            "expires_at": auth.expires_at.isoformat() if auth.expires_at else None,
        }
        for auth in auths
    ]
    cart_draft_item = None
    if cart is not None:
        cart_draft_item = {
            "source_id": f"cart_draft:{cart.cart_id}",
            "cart_no": cart.cart_no,
            "total_amount": float(cart.total_amount),
            "items": [
                {
                    "product_id": row.product_id,
                    "product_name": row.product_name_snapshot,
                    "unit_price": float(row.unit_price),
                    "quantity": row.quantity,
                }
                for row in cart_rows
            ],
        }
    # 附带客户跨会话长期画像与近期情节记忆，让人工客服一秒了解老客户偏好与雷区
    memory_profile_items: list[dict] = []
    memory_episode_items: list[dict] = []
    if settings.ltm_enabled and task.customer_id:
        try:
            profiles = await memory_repository.list_active_profiles(
                task.customer_id, limit=settings.ltm_profile_max_items
            )
            memory_profile_items = [
                {
                    "source_id": f"user_memory_profile:{p.id}",
                    "category": p.category,
                    "memory_key": p.memory_key,
                    "memory_value": p.memory_value,
                }
                for p in profiles
            ]
            episodes = await memory_repository.list_recent_episodes(
                task.customer_id, limit=settings.ltm_episode_top_k
            )
            memory_episode_items = [
                {
                    "source_id": f"user_memory_episode:{ep.id}",
                    "episode_type": ep.episode_type,
                    "summary": ep.summary,
                    "created_at": ep.created_at.isoformat() if ep.created_at else None,
                }
                for ep in episodes
            ]
        except Exception:
            logger.warning("handoff load long-term memory failed id=%s", handoff_id, exc_info=True)

    sources = [
        item["source_id"]
        for item in message_items + audit_items + authorization_items + memory_profile_items + memory_episode_items
    ]
    if cart_draft_item is not None:
        sources.append(cart_draft_item["source_id"])
    return {
        "handoff_id": handoff_id,
        "conversation_id": task.conversation_id,
        "customer_id": task.customer_id,
        "reason_code": task.reason_code,
        "messages": message_items,
        "tool_audits": audit_items,
        "authorizations": authorization_items,
        "cart_draft": cart_draft_item,
        "user_memory_profiles": memory_profile_items,
        "user_memory_episodes": memory_episode_items,
        "source_ids": sources,
        "upto_message_id": messages[-1].id if messages else 0,
        "conversation_control_mode": conversation.control_mode if conversation else None,
    }


def _context_text(context: dict) -> str:
    lines = [
        f"任务原因: {context['reason_code']}",
        "客户与客服消息:",
    ]
    for item in context["messages"]:
        lines.append(f"[{item['source_id']}] {item['sender_type']}: {item['content']}")
    if context["tool_audits"]:
        lines.append("工具审计:")
        for item in context["tool_audits"]:
            outcome = item["result_summary"] or item["error_message"] or "无结果摘要"
            lines.append(
                f"[{item['source_id']}] {item['tool_name']} {item['status']} "
                f"重试{item['retry_count']}次: {outcome}"
            )
    if context["authorizations"]:
        lines.append("授权引用:")
        for item in context["authorizations"]:
            lines.append(
                f"[{item['source_id']}] order_id={item['order_id']} "
                f"case_id={item['case_id'] or '-'} purpose={item['purpose'] or '-'}"
            )
    cart_draft = context.get("cart_draft")
    if cart_draft:
        item_desc = "、".join(
            f"{it['product_id']} {it['product_name']}×{it['quantity']}(¥{it['unit_price']:.2f})"
            for it in cart_draft.get("items", [])
        ) or "无明细"
        lines.append("售前意向单草稿:")
        lines.append(
            f"[{cart_draft['source_id']}] cart_no={cart_draft['cart_no']} "
            f"合计=¥{cart_draft['total_amount']:.2f} 明细={item_desc}"
        )
    if context.get("user_memory_profiles"):
        lines.append("客户长期画像(跨会话偏好):")
        for item in context["user_memory_profiles"]:
            lines.append(
                f"[{item['source_id']}] {item['category']}/{item['memory_key']}={item['memory_value']}"
            )
    if context.get("user_memory_episodes"):
        lines.append("客户近期跨会话历史情节:")
        for item in context["user_memory_episodes"]:
            lines.append(
                f"[{item['source_id']}] ({item['episode_type']}) {item['summary']}"
            )
    return "\n".join(lines)


async def generate_summary(handoff_id: int) -> dict:
    lock = _summary_locks.setdefault(handoff_id, asyncio.Lock())
    if lock.locked():
        raise ValueError("summary_busy")
    async with lock:
        generation_id = uuid4().hex
        context = await build_context(handoff_id)
        async with db.async_session() as session:
            task = await session.scalar(select(HandoffTask).where(HandoffTask.id == handoff_id))
            if task is None:
                raise ValueError("handoff_not_found")
            task.summary_generation_id = generation_id
            task.summary_status = "missing"
            task.summary_error_code = None
            await session.commit()
        try:
            model = llm.structured(HandoffSummary, slot="summary")
            result: HandoffSummary = await asyncio.wait_for(
                (HANDOFF_SUMMARY_PROMPT | model).ainvoke(
                    {"context": _context_text(context)}
                ),
                timeout=10.0,
            )
            source_set = set(context["source_ids"])
            invalid = [source for source in result.source_ids if source not in source_set]
            if invalid:
                raise ValueError("summary_invalid_source")
            summary = json.dumps(result.model_dump(), ensure_ascii=False)
            model_name = settings.summary_model or settings.chat_model
            async with db.async_session() as session:
                task = await session.scalar(select(HandoffTask).where(
                    HandoffTask.id == handoff_id
                ).with_for_update())
                if task is None:
                    raise ValueError("handoff_not_found")
                if task.summary_generation_id != generation_id:
                    raise ValueError("summary_stale")
                task.context_summary = summary
                task.context_sources = context["source_ids"]
                task.context_upto_message_id = context["upto_message_id"]
                task.summary_upto_message_id = context["upto_message_id"]
                task.summary_model = model_name
                task.summary_prompt_version = "handoff-summary-v1"
                task.summary_status = "ready"
                task.summary_error_code = None
                await session.commit()
            return {
                "summary_status": "ready",
                "generation_id": generation_id,
                "context_summary": summary,
                "context_sources": context["source_ids"],
                "context_upto_message_id": context["upto_message_id"],
            }
        except Exception as exc:
            logger.warning("handoff summary failed id=%s error=%s", handoff_id, type(exc).__name__)
            async with db.async_session() as session:
                task = await session.scalar(select(HandoffTask).where(
                    HandoffTask.id == handoff_id
                ).with_for_update())
                if task is not None and task.summary_generation_id == generation_id:
                    task.summary_status = "failed"
                    task.summary_error_code = (
                        "timeout" if isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                        else str(exc)[:64] or "summary_failed"
                    )
                    task.context_sources = context["source_ids"]
                    task.context_upto_message_id = context["upto_message_id"]
                    await session.commit()
            raise
