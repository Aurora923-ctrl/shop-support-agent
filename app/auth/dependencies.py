import hmac
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from app.auth.session import SessionStore, get_session_store
from app.config import settings
from app.db import repository


@dataclass(frozen=True)
class Principal:
    user_id: str
    username: str
    role: str
    session_id_hash: str


async def get_current_principal(
    request: Request,
    store: SessionStore = Depends(get_session_store),
) -> Principal:
    session_id = request.cookies.get(settings.session_cookie_name)
    if not session_id:
        raise HTTPException(status_code=401, detail="请先登录")
    try:
        session = await store.get(session_id)
        if session is None:
            raise HTTPException(status_code=401, detail="登录状态已失效")
        user = await repository.get_user_by_id(session.user_id)
    except HTTPException:
        raise
    except (RedisError, SQLAlchemyError) as exc:
        raise HTTPException(status_code=503, detail="认证服务暂时不可用") from exc
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="登录状态已失效")
    request.state.auth_session = session
    return Principal(
        user_id=user.id,
        username=user.username,
        role=user.role,
        session_id_hash=SessionStore.key_for(session_id).rsplit(":", 1)[-1],
    )


async def require_customer(
    principal: Principal = Depends(get_current_principal),
) -> Principal:
    if principal.role == "support":
        raise HTTPException(status_code=403, detail="客服账号不能访问客户接口")
    return principal


async def require_support(
    principal: Principal = Depends(get_current_principal),
) -> Principal:
    if principal.role != "support":
        raise HTTPException(status_code=403, detail="需要客服权限")
    return principal


async def require_admin(
    principal: Principal = Depends(get_current_principal),
) -> Principal:
    if principal.role != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return principal


async def require_csrf(
    request: Request,
    principal: Principal = Depends(get_current_principal),
) -> None:
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    origins = {
        origin.strip()
        for origin in settings.allowed_origins.split(",")
        if origin.strip()
    }
    if request.headers.get("origin") not in origins:
        raise HTTPException(status_code=403, detail="请求来源不被允许")
    session = getattr(request.state, "auth_session", None)
    submitted = request.headers.get("x-csrf-token", "")
    if session is None or not submitted or not hmac.compare_digest(
        submitted, session.csrf_token
    ):
        raise HTTPException(status_code=403, detail="CSRF 校验失败")
