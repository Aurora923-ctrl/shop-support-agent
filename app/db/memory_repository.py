"""长期记忆 MySQL 仓储：结构化用户画像（带版本/冲突消解/幂等去重）+ 情节记忆台账。"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import and_, or_, select

import app.db.base as db
from app.db.models import UserMemoryEpisode, UserMemoryProfile

logger = logging.getLogger(__name__)

VALID_PROFILE_CATEGORIES = frozenset({
    "shopping_preference",
    "device_context",
    "service_preference",
    "constraint",
})
VALID_EPISODE_TYPES = frozenset({
    "aftersales",
    "complaint",
    "presales",
    "preference_event",
})


def profile_content_hash(category: str, memory_key: str, memory_value: str) -> str:
    raw = f"{category.strip().lower()}|{memory_key.strip().lower()}|{memory_value.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def episode_content_hash(episode_type: str, summary: str) -> str:
    raw = f"{episode_type.strip().lower()}|{summary.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


async def list_active_profiles(
    user_id: str,
    *,
    limit: int = 12,
    now: datetime | None = None,
) -> list[UserMemoryProfile]:
    """按稳定顺序返回用户当前生效的画像条目（未过期、status=active）。"""
    if not user_id:
        return []
    ts = now or datetime.now(UTC).replace(tzinfo=None)
    async with db.async_session() as session:
        stmt = (
            select(UserMemoryProfile)
            .where(
                UserMemoryProfile.user_id == user_id,
                UserMemoryProfile.status == "active",
                or_(
                    UserMemoryProfile.expires_at.is_(None),
                    UserMemoryProfile.expires_at > ts,
                ),
            )
            .order_by(
                UserMemoryProfile.category.asc(),
                UserMemoryProfile.memory_key.asc(),
                UserMemoryProfile.id.asc(),
            )
            .limit(limit)
        )
        return list((await session.scalars(stmt)).all())


async def apply_profile_operation(
    *,
    user_id: str,
    operation: str,
    category: str,
    memory_key: str,
    memory_value: str = "",
    confidence: float = 0.8,
    source_conversation_id: int | None = None,
    expires_at: datetime | None = None,
) -> dict:
    """对单条画像执行 ADD / UPDATE / INVALIDATE，保证冲突消解、版本递增与幂等去重。"""
    op = operation.strip().upper()
    cat = category.strip()
    key = memory_key.strip()[:64]
    val = memory_value.strip()[:512]
    if not user_id or not key or cat not in VALID_PROFILE_CATEGORIES:
        return {"action": "noop", "reason": "invalid_input"}

    async with db.async_session() as session:
        existing_active = list((await session.scalars(
            select(UserMemoryProfile)
            .where(
                UserMemoryProfile.user_id == user_id,
                UserMemoryProfile.category == cat,
                UserMemoryProfile.memory_key == key,
                UserMemoryProfile.status == "active",
            )
            .order_by(UserMemoryProfile.id.desc())
        )).all())

        if op == "INVALIDATE":
            if not existing_active:
                return {"action": "noop", "reason": "nothing_to_invalidate"}
            for row in existing_active:
                row.status = "invalidated"
            await session.commit()
            return {"action": "invalidated", "count": len(existing_active)}

        if op not in {"ADD", "UPDATE"} or not val:
            return {"action": "noop", "reason": "unsupported_or_empty"}

        c_hash = profile_content_hash(cat, key, val)
        # 幂等检查：相同 (user_id, content_hash) 已存在时，直接复用或重新激活
        dup = await session.scalar(
            select(UserMemoryProfile).where(
                UserMemoryProfile.user_id == user_id,
                UserMemoryProfile.content_hash == c_hash,
            )
        )
        if dup is not None:
            if dup.status == "active":
                return {"action": "noop", "id": dup.id, "reason": "duplicate_active"}
            max_ver = max((r.version for r in existing_active), default=dup.version)
            dup.status = "active"
            dup.superseded_by = None
            dup.version = max_ver + 1
            dup.confidence = Decimal(f"{max(0.0, min(1.0, confidence)):.3f}")
            dup.source_conversation_id = source_conversation_id
            dup.expires_at = expires_at
            for old in existing_active:
                if old.id != dup.id:
                    old.status = "superseded"
                    old.superseded_by = dup.id
            await session.commit()
            return {"action": "reactivated", "id": dup.id, "version": dup.version}

        next_version = max((r.version for r in existing_active), default=0) + 1
        new_row = UserMemoryProfile(
            user_id=user_id,
            category=cat,
            memory_key=key,
            memory_value=val,
            confidence=Decimal(f"{max(0.0, min(1.0, confidence)):.3f}"),
            status="active",
            source_conversation_id=source_conversation_id,
            content_hash=c_hash,
            version=next_version,
            expires_at=expires_at,
        )
        session.add(new_row)
        await session.flush()

        for old in existing_active:
            old.status = "superseded"
            old.superseded_by = new_row.id

        await session.commit()
        return {
            "action": "updated" if existing_active else "added",
            "id": new_row.id,
            "version": next_version,
            "superseded_ids": [old.id for old in existing_active],
        }


async def create_episode(
    *,
    user_id: str,
    conversation_id: int,
    episode_type: str,
    summary: str,
) -> tuple[UserMemoryEpisode | None, bool]:
    """幂等写入一条情节记忆；返回 (row, created)。"""
    etype = episode_type.strip()
    text = summary.strip()[:1024]
    if not user_id or not text or etype not in VALID_EPISODE_TYPES:
        return None, False

    c_hash = episode_content_hash(etype, text)
    async with db.async_session() as session:
        existing = await session.scalar(
            select(UserMemoryEpisode).where(
                UserMemoryEpisode.user_id == user_id,
                UserMemoryEpisode.content_hash == c_hash,
            )
        )
        if existing is not None:
            return existing, False
        row = UserMemoryEpisode(
            user_id=user_id,
            conversation_id=conversation_id,
            episode_type=etype,
            summary=text,
            content_hash=c_hash,
            status="active",
            vectorized="pending",
        )
        session.add(row)
        await session.commit()
        await session.refresh(row)
        return row, True


async def mark_episode_vectorized(episode_id: int, status: str) -> None:
    if status not in {"done", "failed", "pending"}:
        return
    async with db.async_session() as session:
        row = await session.get(UserMemoryEpisode, episode_id)
        if row is not None:
            row.vectorized = status
            await session.commit()


async def list_recent_episodes(user_id: str, *, limit: int = 5) -> list[UserMemoryEpisode]:
    """按时间倒序返回用户最近的生效情节记忆（供 Handoff 交接及兜底用）。"""
    if not user_id:
        return []
    async with db.async_session() as session:
        stmt = (
            select(UserMemoryEpisode)
            .where(
                UserMemoryEpisode.user_id == user_id,
                UserMemoryEpisode.status == "active",
            )
            .order_by(UserMemoryEpisode.created_at.desc(), UserMemoryEpisode.id.desc())
            .limit(limit)
        )
        return list((await session.scalars(stmt)).all())


async def search_episodes_fallback(
    user_id: str,
    query: str,
    *,
    limit: int = 5,
) -> list[dict]:
    """Milvus 不可用时的 MySQL 降级检索：严格按 user_id 过滤 + 关键词/近期排序。"""
    if not user_id:
        return []
    terms = [t for t in query.strip().split() if t]
    async with db.async_session() as session:
        conditions = [
            UserMemoryEpisode.user_id == user_id,
            UserMemoryEpisode.status == "active",
        ]
        if terms:
            conditions.append(
                or_(*(UserMemoryEpisode.summary.contains(t) for t in terms[:5]))
            )
        stmt = (
            select(UserMemoryEpisode)
            .where(and_(*conditions))
            .order_by(UserMemoryEpisode.created_at.desc(), UserMemoryEpisode.id.desc())
            .limit(limit)
        )
        rows = list((await session.scalars(stmt)).all())
        if not rows and terms:
            # 关键词全未命中时回落最近若干条，避免直接空手而归
            rows = await list_recent_episodes(user_id, limit=limit)
        return [
            {
                "id": r.id,
                "user_id": r.user_id,
                "conversation_id": r.conversation_id,
                "episode_type": r.episode_type,
                "summary": r.summary,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "score": 0.5,
                "source": "mysql_fallback",
            }
            for r in rows
        ]


async def invalidate_profile_by_id(user_id: str, profile_id: int) -> bool:
    """用户主动遗忘/删除单条画像（严格校验 user_id 归属，软删保留审计链）。"""
    if not user_id or profile_id <= 0:
        return False
    async with db.async_session() as session:
        row = await session.scalar(
            select(UserMemoryProfile).where(
                UserMemoryProfile.id == profile_id,
                UserMemoryProfile.user_id == user_id,
                UserMemoryProfile.status == "active",
            )
        )
        if row is None:
            return False
        row.status = "invalidated"
        await session.commit()
        return True


async def invalidate_episode_by_id(user_id: str, episode_id: int) -> bool:
    """用户主动遗忘/删除单条情节记忆（严格校验 user_id 归属）。"""
    if not user_id or episode_id <= 0:
        return False
    async with db.async_session() as session:
        row = await session.scalar(
            select(UserMemoryEpisode).where(
                UserMemoryEpisode.id == episode_id,
                UserMemoryEpisode.user_id == user_id,
                UserMemoryEpisode.status == "active",
            )
        )
        if row is None:
            return False
        row.status = "invalidated"
        await session.commit()
        return True


async def list_unvectorized_episodes(*, limit: int = 50) -> list[UserMemoryEpisode]:
    """查询尚未成功写入 Milvus 的活跃情节（pending / failed），供补偿任务补嵌。"""
    async with db.async_session() as session:
        stmt = (
            select(UserMemoryEpisode)
            .where(
                UserMemoryEpisode.status == "active",
                UserMemoryEpisode.vectorized.in_(("pending", "failed")),
            )
            .order_by(UserMemoryEpisode.id.asc())
            .limit(limit)
        )
        return list((await session.scalars(stmt)).all())
