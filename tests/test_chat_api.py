import json

import httpx
import pytest

from app.graph import runtime
from app.main import app


@pytest.mark.parametrize("kind", ["select_order", "select_refund_item", "describe_refund_issue", "select_refund_case"])
async def test_explicit_cancel_resumes_pending_selection(monkeypatch, kind):
    called = []

    async def pending(*_):
        return {"control_mode": "bot", "control_version": 5,
                "pending_status": "present", "pending_interrupt": kind}

    async def resume(*args):
        called.append(args)
        yield {"type": "delta", "text": "已取消本次操作"}
        yield {"type": "done", "conversation_id": 7}

    monkeypatch.setattr(runtime, "preflight_turn", pending)
    monkeypatch.setattr(runtime, "stream_resume", resume)
    async with _client() as client:
        blocked = await client.post("/api/chat", json={"conversation_id": 7, "message": "查物流"})
        assert blocked.status_code == 409
        response = await client.post("/api/chat", json={"conversation_id": 7, "message": "先不退了"})
    assert response.status_code == 200 and "已取消" in response.text
    assert called == [("u1", 7, {"cancelled": True}, 5)]


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def _collect_sse(resp) -> list[str]:
    return [ln async for ln in resp.aiter_lines()]


def _data_payloads(lines: list[str]) -> list[dict]:
    out = []
    for ln in lines:
        if ln.startswith("data: "):
            payload = ln[len("data: "):]
            if payload != "[DONE]":
                out.append(json.loads(payload))
    return out


def _fake_stream_turn(events: list[dict]):
    async def fake(user_id, message, conversation_id):
        for ev in events:
            yield ev
    return fake


async def test_chat_tool_path_streams_badge_and_answer(monkeypatch):
    events = [
        {"type": "tool", "name": "query_logistics"},
        {"type": "delta", "text": "您的订单 "},
        {"type": "delta", "text": "1001 "},
        {"type": "delta", "text": "正在运输中。"},
        {"type": "done", "conversation_id": 7},
    ]
    monkeypatch.setattr(runtime, "stream_turn", _fake_stream_turn(events))

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat",
            json={"user_id": "u1", "message": "订单 1001 到哪了"},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            lines = await _collect_sse(resp)

    payloads = _data_payloads(lines)
    tools = [p for p in payloads if p.get("event") == "tool"]
    assert tools and tools[0]["name"] == "query_logistics"     # 工具轨迹徽章帧
    deltas = "".join(p["delta"] for p in payloads if "delta" in p)
    assert deltas == "您的订单 1001 正在运输中。"                 # 逐 token 流式最终答
    done = [p for p in payloads if p.get("event") == "done"]
    assert done and done[0]["conversation_id"] == 7
    assert "data: [DONE]" in lines


async def test_chat_no_tool_returns_answer(monkeypatch):
    events = [
        {"type": "delta", "text": "你好,喵~"},
        {"type": "done", "conversation_id": 3},
    ]
    monkeypatch.setattr(runtime, "stream_turn", _fake_stream_turn(events))

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat", json={"user_id": "u1", "message": "你好"},
        ) as resp:
            lines = await _collect_sse(resp)

    payloads = _data_payloads(lines)
    assert [p for p in payloads if p.get("event") == "tool"] == []
    assert "".join(p["delta"] for p in payloads if "delta" in p) == "你好,喵~"
    cid = next(p["conversation_id"] for p in payloads if p.get("event") == "done")
    assert cid == 3


async def test_chat_partial_answer_emits_error_metadata_without_done(monkeypatch):
    events = [
        {"type": "delta", "text": "部分答复"},
        {"type": "partial_error", "conversation_id": 12, "saved": True},
    ]
    monkeypatch.setattr(runtime, "stream_turn", _fake_stream_turn(events))

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat", json={"user_id": "u1", "message": "问个问题"},
        ) as resp:
            lines = await _collect_sse(resp)

    assert "data: {\"delta\": \"部分答复\"}" in lines
    assert "event: error" in lines
    idx = lines.index("event: error")
    payload = next(
        json.loads(line[len("data: "):])
        for line in lines[idx + 1:]
        if line.startswith("data: ")
    )
    assert payload["partial"] is True
    assert payload["saved"] is True
    assert payload["conversation_id"] == 12
    assert "data: [DONE]" not in lines


async def test_chat_stream_includes_citations(monkeypatch):
    events = [
        {"type": "delta", "text": "根据知识库,退货需 7 天内。"},
        {"type": "citations", "items": [{"chunk_id": 1, "title": "退货政策"}]},
        {"type": "done", "conversation_id": 4},
    ]
    monkeypatch.setattr(runtime, "stream_turn", _fake_stream_turn(events))

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat", json={"user_id": "u1", "message": "怎么退货"},
        ) as resp:
            lines = await _collect_sse(resp)

    payloads = _data_payloads(lines)
    citations = [p for p in payloads if p.get("event") == "citations"]
    assert citations and citations[0]["items"] == [{"chunk_id": 1, "title": "退货政策"}]


async def test_chat_stream_includes_actions(monkeypatch):
    async def fake_stream(user_id, message, conversation_id):
        yield {"type": "delta", "text": "抱歉"}
        yield {"type": "actions", "items": [{"type": "transfer_human"},
                                            {"type": "create_ticket", "draft": {}}]}
        yield {"type": "done", "conversation_id": 5}

    monkeypatch.setattr(runtime, "stream_turn", fake_stream)

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat", json={"user_id": "u1", "message": "我要投诉"},
        ) as resp:
            lines = await _collect_sse(resp)

    body = "\n".join(lines)
    assert '"event": "actions"' in body
    assert '"delta": "抱歉"' in body
    assert "[DONE]" in body

    payloads = _data_payloads(lines)
    actions = next(p for p in payloads if p.get("event") == "actions")
    assert actions["items"] == [{"type": "transfer_human"},
                                 {"type": "create_ticket", "draft": {}}]
    done = next(p for p in payloads if p.get("event") == "done")
    assert done["conversation_id"] == 5


async def test_chat_pending_state_unavailable_fails_closed(monkeypatch):
    async def fake_preflight(user_id, conversation_id):
        return {"control_mode": "bot", "control_version": 0,
                "pending_status": "unavailable", "pending_interrupt": None}

    monkeypatch.setattr(runtime, "preflight_turn", fake_preflight)
    async with _client() as client:
        response = await client.post("/api/chat", json={
            "user_id": "u1", "message": "继续", "conversation_id": 7})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "pending_state_unavailable"


async def test_chat_existing_confirmation_blocks_new_turn(monkeypatch):
    async def fake_preflight(user_id, conversation_id):
        return {"control_mode": "bot", "control_version": 0,
                "pending_status": "present", "pending_interrupt": "confirm_ticket"}

    monkeypatch.setattr(runtime, "preflight_turn", fake_preflight)
    async with _client() as client:
        response = await client.post("/api/chat", json={
            "user_id": "u1", "message": "另外一个问题", "conversation_id": 7})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "pending_confirmation"


async def test_chat_unknown_conversation_is_rejected_before_stream(monkeypatch):
    async def fake_stream(user_id, message, conversation_id):
        raise runtime.ConversationNotFound(conversation_id)
        yield  # pragma: no cover - 让函数保持生成器形态

    monkeypatch.setattr(runtime, "stream_turn", fake_stream)

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat",
            json={"user_id": "u1", "message": "在吗", "conversation_id": 999999},
        ) as resp:
            assert resp.status_code == 404
            lines = await _collect_sse(resp)

    assert lines == ['{"detail":"会话不存在"}']


async def test_chat_db_error_emits_error_frame(monkeypatch):
    from sqlalchemy.exc import SQLAlchemyError

    async def fake_stream(user_id, message, conversation_id):
        raise SQLAlchemyError("boom")
        yield  # pragma: no cover

    monkeypatch.setattr(runtime, "stream_turn", fake_stream)

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat", json={"user_id": "u1", "message": "在吗"},
        ) as resp:
            assert resp.status_code == 200
            lines = await _collect_sse(resp)

    assert "event: error" in lines
    idx = lines.index("event: error")
    payload = next(json.loads(l[len("data: "):]) for l in lines[idx + 1:] if l.startswith("data: "))
    assert payload["message"] == "数据库暂时不可用,请稍后重试"
    assert "data: [DONE]" not in lines


async def test_chat_generic_error_emits_error_frame(monkeypatch):
    async def fake_stream(user_id, message, conversation_id):
        raise RuntimeError("上游挂了")
        yield  # pragma: no cover

    monkeypatch.setattr(runtime, "stream_turn", fake_stream)

    async with _client() as client:
        async with client.stream(
            "POST", "/api/chat", json={"user_id": "u1", "message": "在吗"},
        ) as resp:
            assert resp.status_code == 200
            lines = await _collect_sse(resp)

    assert "event: error" in lines
    idx = lines.index("event: error")
    payload = next(json.loads(l[len("data: "):]) for l in lines[idx + 1:] if l.startswith("data: "))
    assert payload["message"] == "上游模型暂时不可用,请稍后重试"
    assert "data: [DONE]" not in lines


async def test_chat_validates_empty_message():
    async with _client() as client:
        resp = await client.post("/api/chat", json={"user_id": "u1", "message": ""})
    assert resp.status_code == 422
