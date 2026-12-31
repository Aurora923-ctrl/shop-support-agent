"""验收配套:会话列表 / 历史消息两个只读接口(路由层,repository 打桩;
真库行为在 test_repository.py::test_list_conversations_* 覆盖)。"""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture()
def conv_client():
    from app.api.conversations import router
    from app.auth.dependencies import Principal, get_current_principal
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.dependency_overrides[get_current_principal] = lambda: Principal(
        user_id="u1", username="test-u1", role="customer", session_id_hash="test"
    )
    return TestClient(test_app)


def test_list_conversations_passes_user_id(conv_client, monkeypatch):
    from app.api import conversations as api
    seen = {}

    async def fake_list(user_id):
        seen["user_id"] = user_id
        return [{"id": 2, "status": "进行中", "preview": "猫粮怎么选",
                 "has_summary": False, "updated_at": None},
                {"id": 1, "status": "进行中", "preview": "订单1001到哪了",
                 "has_summary": True, "updated_at": None}]
    monkeypatch.setattr(api.repository, "list_conversations", fake_list)

    r = conv_client.get("/api/conversations")
    assert r.status_code == 200 and seen["user_id"] == "u1"
    items = r.json()["items"]
    assert [it["id"] for it in items] == [2, 1]
    assert items[1]["has_summary"] is True


def test_list_messages_serializes_dialog(conv_client, monkeypatch):
    from app.api import conversations as api

    async def fake_get(cid):
        return SimpleNamespace(user_id="u1")

    async def fake_msgs(cid):
        return [SimpleNamespace(role="user", content="订单1001到哪了", created_at=None),
                SimpleNamespace(role="assistant", content="在路上", is_partial=True,
                                 created_at=None)]
    monkeypatch.setattr(api.repository, "get_conversation", fake_get)
    monkeypatch.setattr(api.repository, "list_dialog_messages", fake_msgs)

    r = conv_client.get("/api/conversations/7/messages")
    assert r.status_code == 200
    assert [(m["role"], m["content"]) for m in r.json()["items"]] == [
        ("user", "订单1001到哪了"), ("assistant", "在路上")]
    assert r.json()["items"][1]["is_partial"] is True


def test_list_messages_404_when_missing(conv_client, monkeypatch):
    from app.api import conversations as api

    async def fake_get(cid):
        return None
    monkeypatch.setattr(api.repository, "get_conversation", fake_get)
    assert conv_client.get("/api/conversations/999999/messages").status_code == 404


def test_list_messages_hides_foreign_conversation(conv_client, monkeypatch):
    from app.api import conversations as api

    async def fake_get(cid):
        return SimpleNamespace(user_id="other-user")

    monkeypatch.setattr(api.repository, "get_conversation", fake_get)
    r = conv_client.get("/api/conversations/7/messages")
    assert r.status_code == 404


def test_list_messages_includes_pending_interrupt(conv_client, monkeypatch):
    """后续修复:bot 模式历史回载带回挂起确认卡负载,前端据此重建卡片。"""
    from app.api import conversations as api

    async def fake_get(cid):
        return SimpleNamespace(user_id="u1")

    async def fake_msgs(cid):
        return []

    async def fake_pending(user_id, cid):
        assert user_id == "u1" and cid == 7
        return {"type": "confirm_cart",
                "preview": {"items": [{"product_id": "P1001", "quantity": 1}],
                            "total_amount": 899.0}}

    monkeypatch.setattr(api.repository, "get_conversation", fake_get)
    monkeypatch.setattr(api.repository, "list_dialog_messages", fake_msgs)
    monkeypatch.setattr(api.runtime, "get_pending_interrupt", fake_pending)

    r = conv_client.get("/api/conversations/7/messages")
    assert r.status_code == 200
    pi = r.json()["pending_interrupt"]
    assert pi["kind"] == "confirm_cart"
    assert pi["preview"]["total_amount"] == 899.0
    assert "type" not in pi   # 对外契约与 SSE interrupt 事件同构,只留 kind


def test_list_messages_pending_interrupt_none_when_absent(conv_client, monkeypatch):
    from app.api import conversations as api

    async def fake_get(cid):
        return SimpleNamespace(user_id="u1")

    async def fake_msgs(cid):
        return []

    async def fake_pending(user_id, cid):
        return None

    monkeypatch.setattr(api.repository, "get_conversation", fake_get)
    monkeypatch.setattr(api.repository, "list_dialog_messages", fake_msgs)
    monkeypatch.setattr(api.runtime, "get_pending_interrupt", fake_pending)

    r = conv_client.get("/api/conversations/7/messages")
    assert r.status_code == 200
    assert r.json()["pending_interrupt"] is None


def test_refund_case_choices_survive_history_reload(conv_client, monkeypatch):
    from app.api import conversations as api

    async def owned(_):
        return SimpleNamespace(user_id="u1")

    async def messages(_):
        return []

    async def pending(*_):
        return {"type": "select_refund_case", "cases": [{"case_id": "RC-OWN", "product_name": "饮水机"}],
                "message": "请选择案件", "prefill": "用户原话"}

    monkeypatch.setattr(api.repository, "get_conversation", owned)
    monkeypatch.setattr(api.repository, "list_dialog_messages", messages)
    monkeypatch.setattr(api.runtime, "get_pending_interrupt", pending)
    result = conv_client.get("/api/conversations/7/messages").json()["pending_interrupt"]
    assert result["kind"] == "select_refund_case"
    assert result["cases"][0]["case_id"] == "RC-OWN"
    assert result["message"] == "请选择案件" and result["prefill"] == "用户原话"
