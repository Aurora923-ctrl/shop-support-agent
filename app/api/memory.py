"""长期记忆用户自管理接口：查看本人画像/情节、主动遗忘单条记忆（合规与纠错闭环）。

所有操作严格按登录态 principal.user_id 隔离，禁止通过参数访问他人记忆。
"""

from fastapi import APIRouter, Depends, HTTPException

from app.auth.dependencies import Principal, get_current_principal, require_csrf
from app.config import settings
from app.db import memory_repository

router = APIRouter()


@router.get("/api/memory")
async def get_my_memory(
    principal: Principal = Depends(get_current_principal),
) -> dict:
    """查看当前用户的活跃长期画像与近期跨会话情节。"""
    profiles = await memory_repository.list_active_profiles(
        principal.user_id, limit=settings.ltm_profile_max_items
    )
    episodes = await memory_repository.list_recent_episodes(
        principal.user_id, limit=settings.ltm_episode_top_k * 2
    )
    return {
        "profiles": [
            {
                "id": p.id,
                "category": p.category,
                "memory_key": p.memory_key,
                "memory_value": p.memory_value,
                "confidence": float(p.confidence),
                "version": p.version,
                "updated_at": p.updated_at.isoformat() if p.updated_at else None,
            }
            for p in profiles
        ],
        "episodes": [
            {
                "id": ep.id,
                "conversation_id": ep.conversation_id,
                "episode_type": ep.episode_type,
                "summary": ep.summary,
                "vectorized": ep.vectorized,
                "created_at": ep.created_at.isoformat() if ep.created_at else None,
            }
            for ep in episodes
        ],
    }


@router.delete("/api/memory/profiles/{profile_id}", dependencies=[Depends(require_csrf)])
async def delete_my_profile(
    profile_id: int,
    principal: Principal = Depends(get_current_principal),
) -> dict:
    """主动遗忘本人的一条长期画像偏好（软删标为 invalidated，保留审计链）。"""
    ok = await memory_repository.invalidate_profile_by_id(principal.user_id, profile_id)
    if not ok:
        raise HTTPException(status_code=404, detail="memory_profile_not_found")
    return {"deleted": True, "id": profile_id}


@router.delete("/api/memory/episodes/{episode_id}", dependencies=[Depends(require_csrf)])
async def delete_my_episode(
    episode_id: int,
    principal: Principal = Depends(get_current_principal),
) -> dict:
    """主动遗忘本人的一条跨会话情节记忆。"""
    ok = await memory_repository.invalidate_episode_by_id(principal.user_id, episode_id)
    if not ok:
        raise HTTPException(status_code=404, detail="memory_episode_not_found")
    return {"deleted": True, "id": episode_id}
