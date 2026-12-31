from argon2 import PasswordHasher
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from app.auth.dependencies import Principal, get_current_principal, require_csrf
from app.auth.schemas import LoginRequest, PrincipalResponse
from app.auth.security import verify_password
from app.auth.session import SessionStore, get_session_store
from app.config import settings
from app.db import repository

router = APIRouter()
_dummy_password_hash = PasswordHasher().hash("mewhelp-invalid-login-placeholder")


def _allowed_origins() -> set[str]:
    return {
        origin.strip()
        for origin in settings.allowed_origins.split(",")
        if origin.strip()
    }


@router.post("/api/auth/login", response_model=PrincipalResponse)
async def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    store: SessionStore = Depends(get_session_store),
) -> PrincipalResponse:
    response.headers["Cache-Control"] = "no-store"
    if request.headers.get("origin") not in _allowed_origins():
        raise HTTPException(status_code=403, detail="请求来源不被允许")
    try:
        user = await repository.get_user_by_username(body.username)
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="认证服务暂时不可用") from exc
    password_hash = user.password_hash if user else _dummy_password_hash
    valid_password = verify_password(password_hash, body.password)
    if user is None or not user.is_active or not valid_password:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    try:
        session_id, csrf_token = await store.create(user.id)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail="认证服务暂时不可用") from exc
    response.set_cookie(
        key=settings.session_cookie_name,
        value=session_id,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
        path="/",
    )
    return PrincipalResponse(
        user_id=user.id, username=user.username, role=user.role, csrf_token=csrf_token
    )


@router.get("/api/auth/me", response_model=PrincipalResponse)
async def current_user(
    request: Request,
    response: Response,
    principal: Principal = Depends(get_current_principal),
) -> PrincipalResponse:
    response.headers["Cache-Control"] = "no-store"
    session = request.state.auth_session
    return PrincipalResponse(
        user_id=principal.user_id,
        username=principal.username,
        role=principal.role,
        csrf_token=session.csrf_token,
    )


@router.post("/api/auth/logout", status_code=204, dependencies=[Depends(require_csrf)])
async def logout(
    request: Request,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    store: SessionStore = Depends(get_session_store),
) -> Response:
    session_id = request.cookies.get(settings.session_cookie_name)
    try:
        if session_id:
            await store.delete(session_id)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail="认证服务暂时不可用") from exc
    response.delete_cookie(
        key=settings.session_cookie_name,
        path="/",
        secure=settings.session_cookie_secure,
        httponly=True,
        samesite="lax",
    )
    response.status_code = 204
    return response
