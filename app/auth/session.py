import hashlib
import json
import secrets
from dataclasses import dataclass

from redis.asyncio import Redis

from app.config import settings


@dataclass(frozen=True)
class Session:
    user_id: str
    csrf_token: str


class SessionStore:
    def __init__(self, redis: Redis):
        self._redis = redis

    @staticmethod
    def key_for(session_id: str) -> str:
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
        return f"auth:session:{digest}"

    async def create(self, user_id: str) -> tuple[str, str]:
        session_id = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        value = json.dumps({"user_id": user_id, "csrf_token": csrf_token})
        await self._redis.set(
            self.key_for(session_id), value, ex=settings.session_ttl_seconds
        )
        return session_id, csrf_token

    async def get(self, session_id: str) -> Session | None:
        value = await self._redis.get(self.key_for(session_id))
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        try:
            data = json.loads(value)
            return Session(user_id=data["user_id"], csrf_token=data["csrf_token"])
        except (json.JSONDecodeError, KeyError, TypeError, UnicodeDecodeError):
            return None

    async def delete(self, session_id: str) -> None:
        await self._redis.delete(self.key_for(session_id))

    async def close(self) -> None:
        await self._redis.aclose()


_store: SessionStore | None = None


def get_session_store() -> SessionStore:
    global _store
    if _store is None:
        _store = SessionStore(Redis.from_url(settings.redis_url))
    return _store


async def close_session_store() -> None:
    global _store
    if _store is not None:
        await _store.close()
        _store = None
