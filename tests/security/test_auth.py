from types import SimpleNamespace

import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError

from app.auth.security import hash_password
from app.auth.session import SessionStore, get_session_store
from app.config import settings
from app.tools.business import list_user_orders, owns_order


@pytest.fixture
def auth_client(monkeypatch):
    from app.db import repository

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = SessionStore(redis)
    users = {
        "customer": SimpleNamespace(
            id="customer-id", username="customer", role="customer",
            password_hash=hash_password("customer-password"), is_active=True,
        ),
        "customer-b": SimpleNamespace(
            id="customer-b-id", username="customer-b",
            role="customer", password_hash=hash_password("customer-b-password"),
            is_active=True,
        ),
        "admin": SimpleNamespace(
            id="admin-id", username="admin", role="admin",
            password_hash=hash_password("admin-password"), is_active=True,
        ),
    }

    async def user_by_username(username):
        return users.get(username)

    async def user_by_id(user_id):
        return next((user for user in users.values() if user.id == user_id), None)

    async def owned_by_another_user(conversation_id):
        return SimpleNamespace(user_id="another-customer-id")

    async def no_review_items(status=None):
        return []

    async def no_chunks():
        return []

    monkeypatch.setattr(repository, "get_user_by_username", user_by_username)
    monkeypatch.setattr(repository, "get_user_by_id", user_by_id)
    monkeypatch.setattr(repository, "get_conversation", owned_by_another_user)
    monkeypatch.setattr(repository, "list_review_queue", no_review_items)
    monkeypatch.setattr(repository, "list_chunk_pairs", no_chunks)

    from app.graph import runtime
    observed = {}

    async def fake_stream_turn(user_id, message, conversation_id):
        observed["user_id"] = user_id
        yield {"type": "done", "conversation_id": conversation_id or 12}

    async def fake_run_turn(user_id, message, conversation_id):
        observed["agent_user_id"] = user_id
        return {
            "conversation_id": conversation_id or 13,
            "state": {"messages": [], "suggested_actions": []},
        }

    monkeypatch.setattr(runtime, "stream_turn", fake_stream_turn)
    monkeypatch.setattr(runtime, "run_turn", fake_run_turn)

    from app.main import app

    app.dependency_overrides[get_session_store] = lambda: store
    app.state.auth_users = users
    app.state.session_store = store
    client = TestClient(app)
    client.app.state.observed = observed
    try:
        yield client
    finally:
        client.close()
        app.dependency_overrides.pop(get_session_store, None)
    import asyncio
    asyncio.run(redis.aclose())


def login(client, username="customer", password="customer-password"):
    return client.post(
        "/api/auth/login",
        headers={"Origin": settings.allowed_origins.split(",")[0]},
        json={"username": username, "password": password},
    )


def write_headers(client):
    return {
        "Origin": settings.allowed_origins.split(",")[0],
        "X-CSRF-Token": client.get("/api/auth/me").json()["csrf_token"],
    }


def test_login_me_and_cookie_attributes(auth_client):
    response = login(auth_client)
    assert response.status_code == 200
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert "path=/" in cookie
    assert "secure" not in cookie
    assert response.json()["role"] == "customer"
    assert "password" not in response.text
    assert settings.session_cookie_name not in response.text

    me = auth_client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["user_id"] == "customer-id"
    assert me.json()["csrf_token"] == response.json()["csrf_token"]


def test_login_errors_are_indistinguishable(auth_client):
    unknown = login(auth_client, "missing", "incorrect")
    wrong_password = login(auth_client, "customer", "incorrect")
    assert unknown.status_code == wrong_password.status_code == 401
    assert unknown.json() == wrong_password.json()


def test_two_customers_have_independent_authenticated_sessions(auth_client):
    customer_a = login(auth_client)
    client_b = TestClient(auth_client.app)
    try:
        customer_b = login(client_b, "customer-b", "customer-b-password")
        assert customer_a.status_code == customer_b.status_code == 200
        assert auth_client.get("/api/auth/me").json()["user_id"] == "customer-id"
        assert client_b.get("/api/auth/me").json()["user_id"] == "customer-b-id"
    finally:
        client_b.close()


def test_forged_cookie_is_rejected(auth_client):
    auth_client.cookies.set(settings.session_cookie_name, "forged")
    response = auth_client.get(
        "/api/auth/me"
    )
    assert response.status_code == 401


def test_disabled_user_session_is_rejected(auth_client):
    login(auth_client)
    auth_client.app.state.auth_users["customer"].is_active = False
    assert auth_client.get("/api/auth/me").status_code == 401


def test_redis_failure_fails_closed(auth_client, monkeypatch):
    login(auth_client)

    async def unavailable(session_id):
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(auth_client.app.state.session_store, "get", unavailable)
    assert auth_client.get("/api/auth/me").status_code == 503


def test_logout_revokes_session(auth_client):
    response = login(auth_client)
    csrf = response.json()["csrf_token"]
    assert auth_client.post(
        "/api/auth/logout",
        headers={"Origin": settings.allowed_origins.split(",")[0], "X-CSRF-Token": csrf},
    ).status_code == 204
    assert auth_client.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Origin": settings.allowed_origins.split(",")[0]}, 403),
        ({"Origin": "https://attacker.example", "X-CSRF-Token": "bad"}, 403),
        (
            {
                "Origin": settings.allowed_origins.split(",")[0],
                "X-CSRF-Token": "bad",
            },
            403,
        ),
    ],
)
def test_logout_requires_csrf_and_allowed_origin(auth_client, headers, status):
    login(auth_client)
    response = auth_client.post("/api/auth/logout", headers=headers)
    assert response.status_code == status
    assert auth_client.get("/api/auth/me").status_code == 200


def test_customer_is_denied_admin_api(auth_client):
    response = login(auth_client)
    headers = {"Origin": settings.allowed_origins.split(",")[0],
               "X-CSRF-Token": response.json()["csrf_token"]}
    assert auth_client.get("/api/admin/overview").status_code == 403
    assert auth_client.post("/api/kb/preview", json={"text": "样例"}, headers=headers).status_code == 403


def test_admin_can_access_admin_api(auth_client):
    login(auth_client, "admin", "admin-password")
    assert auth_client.post(
        "/api/kb/preview",
        json={"text": "样例"},
        headers=write_headers(auth_client),
    ).status_code == 200


def test_spoofed_body_user_id_does_not_change_chat_principal(auth_client):
    login(auth_client)
    response = auth_client.post(
        "/api/chat",
        json={"user_id": "admin-id", "message": "hello"},
        headers=write_headers(auth_client),
    )
    assert response.status_code == 200
    assert auth_client.app.state.observed["user_id"] == "customer-id"


def test_spoofed_body_user_id_does_not_change_agent_principal(auth_client):
    login(auth_client)
    response = auth_client.post(
        "/api/agent",
        json={"user_id": "admin-id", "message": "hello"},
        headers=write_headers(auth_client),
    )
    assert response.status_code == 200
    assert auth_client.app.state.observed["agent_user_id"] == "customer-id"


def test_customer_cannot_read_another_users_conversation(auth_client):
    login(auth_client)
    response = auth_client.get("/api/conversations/99/messages")
    assert response.status_code == 404


def test_legacy_refund_endpoint_is_removed(auth_client):
    login(auth_client)
    response = auth_client.post(
        "/api/actions/create-refund",
        headers=write_headers(auth_client),
        json={
            "conversation_id": 99,
            "order_id": "demo-customer-b-1",
            "reason": "质量问题",
            "authorization": "a" * 32,
        },
    )
    assert response.status_code == 404


def test_foreign_feedback_is_rejected_before_snapshot_or_write(auth_client, monkeypatch):
    from app.api import feedback

    called = {"snapshot": False, "write": False}

    async def get_snapshot(conversation_id):
        called["snapshot"] = True
        raise AssertionError("foreign feedback must not read a snapshot")

    async def insert_feedback(*args, **kwargs):
        called["write"] = True
        raise AssertionError("foreign feedback must not be stored")

    monkeypatch.setattr(feedback.runtime, "get_turn_snapshot", get_snapshot)
    monkeypatch.setattr(feedback.repository, "insert_low_confidence", insert_feedback)
    login(auth_client)
    response = auth_client.post(
        "/api/feedback",
        headers=write_headers(auth_client),
        json={"conversation_id": 99, "rating": "down", "question": "test"},
    )
    assert response.status_code == 404
    assert called == {"snapshot": False, "write": False}


def test_foreign_resume_is_rejected_before_graph_execution(auth_client, monkeypatch):
    from app.graph import runtime

    called = False

    def get_graph():
        nonlocal called
        called = True
        raise AssertionError("foreign resume must not access the graph")

    monkeypatch.setattr(runtime, "get_graph", get_graph)
    login(auth_client)
    response = auth_client.post(
        "/api/actions/resume",
        headers=write_headers(auth_client),
        json={"conversation_id": 99, "control_version": 0, "order_id": "1001"},
    )
    assert response.status_code == 404
    assert response.text == '{"detail":"会话不存在"}'
    assert called is False


def test_direct_ticket_action_is_removed(auth_client):
    login(auth_client)
    response = auth_client.post(
        "/api/actions/create-ticket",
        headers=write_headers(auth_client),
        json={
            "conversation_id": 99,
            "description": "foreign conversation ticket",
            "ticket_type": "投诉",
        },
    )
    assert response.status_code == 404


def test_business_request_schema_does_not_expose_user_id():
    from app.main import app

    schema = app.openapi()
    for path in ("/api/chat", "/api/agent", "/api/actions/resume",
                 "/api/feedback"):
        body = schema["paths"][path]["post"]["requestBody"]
        schema_ref = body["content"]["application/json"]["schema"]["$ref"]
        model = schema_ref.rsplit("/", 1)[-1]
        assert "user_id" not in schema["components"]["schemas"][model].get("properties", {})
    assert "/api/actions/create-refund" not in schema["paths"]


async def test_private_demo_orders_are_isolated_between_users(db_session_factory):
    from sqlalchemy import text

    from scripts.seed_ecommerce import _SEED_SQL, _split_sql

    stmts = [s.strip() for s in _split_sql(
        _SEED_SQL.read_text(encoding="utf-8")) if s.strip()]
    async with db_session_factory() as session:
        for stmt in stmts:
            await session.execute(text(stmt))
        await session.commit()

    customer_a_orders = await list_user_orders("u-alice")
    customer_b_orders = await list_user_orders("u-bob")
    private_order = next(
        order["order_id"] for order in customer_a_orders
        if order["order_id"] not in ("1001", "2002")
    )
    assert await owns_order("u-alice", private_order)
    assert not await owns_order("u-bob", private_order)
    assert set(order["order_id"] for order in customer_a_orders) & set(
        order["order_id"] for order in customer_b_orders
    ) == {"1001", "2002"}


def test_session_store_does_not_use_raw_session_id_as_redis_key():
    assert SessionStore.key_for("sample-session") != "auth:session:sample-session"
    assert len(SessionStore.key_for("sample-session").rsplit(":", 1)[-1]) == 64


@pytest.mark.asyncio
async def test_session_store_uses_ttl_and_returns_none_after_expiry(monkeypatch):
    monkeypatch.setattr(settings, "session_ttl_seconds", 60)
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = SessionStore(redis)
    session_id, _ = await store.create("customer-id")
    key = SessionStore.key_for(session_id)
    assert 0 < await redis.ttl(key) <= 60
    await redis.pexpire(key, 1)
    import asyncio
    await asyncio.sleep(0.01)
    assert await store.get(session_id) is None
    await redis.aclose()
