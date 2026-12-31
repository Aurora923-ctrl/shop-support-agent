def test_resume_fails_closed_when_pending_state_is_unavailable(client, monkeypatch):
    from app.graph import runtime

    async def unavailable(*_):
        return {"control_mode": "bot", "control_version": 0,
                "pending_status": "unavailable", "pending_interrupt": None}

    monkeypatch.setattr(runtime, "preflight_turn", unavailable)
    response = client.post("/api/actions/resume", json={
        "conversation_id": 7, "control_version": 0, "confirmed": True})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "pending_state_unavailable"


def test_resume_rejects_confirmation_when_no_interrupt_is_pending(client, monkeypatch):
    from app.graph import runtime

    async def none(*_):
        return {"control_mode": "bot", "control_version": 0,
                "pending_status": "none", "pending_interrupt": None}

    async def no_recovery(*_):
        return None

    monkeypatch.setattr(runtime, "preflight_turn", none)
    monkeypatch.setattr(runtime, "recover_ticket_confirmation", no_recovery)
    response = client.post("/api/actions/resume", json={
        "conversation_id": 7, "control_version": 0, "confirmed": True})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "no_pending_confirmation"


def test_resume_rejects_confirmation_for_different_pending_action(client, monkeypatch):
    from app.graph import runtime

    async def order_pending(*_):
        return {"control_mode": "bot", "control_version": 0,
                "pending_status": "present", "pending_interrupt": "select_order"}

    monkeypatch.setattr(runtime, "preflight_turn", order_pending)
    response = client.post("/api/actions/resume", json={
        "conversation_id": 7, "control_version": 0, "confirmed": True})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "pending_confirmation_mismatch"


def test_resume_replays_committed_ticket_result_after_lost_response(client, monkeypatch):
    from app.graph import runtime

    async def none(*_):
        return {"control_mode": "bot", "control_version": 4,
                "pending_status": "none", "pending_interrupt": None}

    async def recovered(*_):
        return {"answer": "已为您创建工单，工单号是 T-RECOVERED，请留意后续联系。"}

    monkeypatch.setattr(runtime, "preflight_turn", none)
    monkeypatch.setattr(runtime, "recover_ticket_confirmation", recovered)
    response = client.post("/api/actions/resume", json={
        "conversation_id": 7, "control_version": 4, "confirmed": True})
    assert response.status_code == 200
    assert "T-RECOVERED" in response.text


def test_cancel_resumes_owned_selection_and_preserves_control_version(client, monkeypatch):
    from app.graph import runtime
    called = []

    async def pending(*_):
        return {"control_mode": "bot", "control_version": 4,
                "pending_status": "present", "pending_interrupt": "select_refund_item"}

    async def resume(*args):
        called.append(args)
        yield {"type": "delta", "text": "已退出"}
        yield {"type": "done", "conversation_id": 7}

    monkeypatch.setattr(runtime, "preflight_turn", pending)
    monkeypatch.setattr(runtime, "stream_resume", resume)
    stale = client.post("/api/actions/resume", json={"conversation_id": 7, "cancel": True, "control_version": 3})
    assert stale.status_code == 409
    response = client.post("/api/actions/resume", json={"conversation_id": 7, "cancel": True, "control_version": 4})
    assert response.status_code == 200
    assert called == [("u1", 7, {"cancelled": True}, 4)]


def test_cancel_cannot_bypass_confirmation_or_mix_actions(client, monkeypatch):
    from app.graph import runtime

    async def pending(*_):
        return {"control_mode": "bot", "control_version": 0,
                "pending_status": "present", "pending_interrupt": "confirm_ticket"}

    monkeypatch.setattr(runtime, "preflight_turn", pending)
    assert client.post("/api/actions/resume", json={"conversation_id": 7, "control_version": 0, "cancel": True}).status_code == 409
    assert client.post("/api/actions/resume", json={"conversation_id": 7, "control_version": 0, "cancel": True, "order_id": "OWN"}).status_code == 400
    assert client.post("/api/actions/resume", json={"conversation_id": 7, "control_version": 0, "cancel": "true"}).status_code == 422


def test_case_selection_is_forwarded_only_for_case_interrupt(client, monkeypatch):
    from app.graph import runtime

    async def pending(*_):
        return {"control_mode": "bot", "control_version": 0,
                "pending_status": "present", "pending_interrupt": "select_refund_case"}

    async def resume(uid, cid, value, version):
        assert value == {"refund_case_id": "RC-OWN"}
        yield {"type": "done", "conversation_id": cid}

    monkeypatch.setattr(runtime, "preflight_turn", pending)
    monkeypatch.setattr(runtime, "stream_resume", resume)
    assert client.post("/api/actions/resume", json={"conversation_id": 7, "control_version": 0, "refund_case_id": "RC-OWN"}).status_code == 200
    assert client.post("/api/actions/resume", json={"conversation_id": 7, "control_version": 0, "order_id": "OWN"}).status_code == 409
