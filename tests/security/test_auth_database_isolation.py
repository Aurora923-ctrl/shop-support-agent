import fakeredis.aioredis
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from app.auth.security import hash_password
from app.auth.session import SessionStore, get_session_store
from app.config import settings
from app.db import repository
from app.db.models import LowConfidenceQuestion, Ticket, User


@pytest_asyncio.fixture
async def isolated_auth_app(db_session_factory):
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = SessionStore(redis)
    users = [
        User(id="auth-db-customer-a", username="auth-db-a",
             password_hash=hash_password("test-password-a"), role="customer",
             is_active=True),
        User(id="auth-db-customer-b", username="auth-db-b",
             password_hash=hash_password("test-password-b"), role="customer",
             is_active=True),
    ]
    async with db_session_factory() as session:
        session.add_all(users)
        await session.commit()

    conversation_a = await repository.create_conversation(users[0].id)
    conversation_b = await repository.create_conversation(users[1].id)
    await repository.append_message(conversation_a, "user", content="A 私有消息")
    await repository.append_message(conversation_b, "user", content="B 私有消息")

    from app.main import app

    app.dependency_overrides[get_session_store] = lambda: store
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client_a:
            async with AsyncClient(transport=transport, base_url="http://test") as client_b:
                yield client_a, client_b, conversation_a, conversation_b, store
    finally:
        app.dependency_overrides.pop(get_session_store, None)
        await redis.aclose()


async def _login(client, username, password):
    response = await client.post(
        "/api/auth/login",
        headers={"Origin": settings.allowed_origins.split(",")[0]},
        json={"username": username, "password": password},
    )
    assert response.status_code == 200
    return response.json()["csrf_token"]


def _write_headers(client, csrf_token):
    return {
        "Origin": settings.allowed_origins.split(",")[0],
        "X-CSRF-Token": csrf_token,
    }


async def test_two_database_users_cannot_cross_read_or_write(isolated_auth_app,
                                                              db_session_factory):
    client_a, client_b, conversation_a, conversation_b, _ = isolated_auth_app
    csrf_a = await _login(client_a, "auth-db-a", "test-password-a")
    csrf_b = await _login(client_b, "auth-db-b", "test-password-b")

    list_a = (await client_a.get("/api/conversations")).json()["items"]
    list_b = (await client_b.get("/api/conversations")).json()["items"]
    assert [item["id"] for item in list_a] == [conversation_a]
    assert [item["id"] for item in list_b] == [conversation_b]

    for client, csrf_token, foreign_id in (
        (client_a, csrf_a, conversation_b),
        (client_b, csrf_b, conversation_a),
    ):
        history = await client.get(f"/api/conversations/{foreign_id}/messages")
        assert history.status_code == 404
        assert "items" not in history.json()

        feedback = await client.post(
            "/api/feedback",
            headers=_write_headers(client, csrf_token),
            json={"conversation_id": foreign_id, "rating": "down",
                  "question": "不应写入低置信问题池"},
        )
        assert feedback.status_code == 404

        refund = await client.post(
            "/api/actions/create-refund",
            headers=_write_headers(client, csrf_token),
            json={"conversation_id": foreign_id, "order_id": "1001",
                  "reason": "质量问题", "authorization": "a" * 32},
        )
        assert refund.status_code == 404

        resumed = await client.post(
            "/api/actions/resume",
            headers=_write_headers(client, csrf_token),
            json={"conversation_id": foreign_id, "control_version": 0, "order_id": "1001"},
        )
        assert resumed.status_code == 404
        assert resumed.json()["detail"] == "会话不存在"

    async with db_session_factory() as session:
        low_confidence_count = await session.scalar(
            select(func.count()).select_from(LowConfidenceQuestion)
        )
        ticket_count = await session.scalar(select(func.count()).select_from(Ticket))
    assert low_confidence_count == 0
    assert ticket_count == 0

    own_history = await client_a.get(
        f"/api/conversations/{conversation_a}/messages"
    )
    assert own_history.status_code == 200
    assert [item["content"] for item in own_history.json()["items"]] == ["A 私有消息"]
