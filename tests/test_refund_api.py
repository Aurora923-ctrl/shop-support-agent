import pytest


@pytest.mark.parametrize(("method", "suffix"), [("post", "appeal"), ("get", "replay")])
def test_optional_refund_endpoints_are_removed(client, method, suffix):
    response = getattr(client, method)(f"/api/refund-cases/RC-removed/{suffix}")
    assert response.status_code == 404


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/api/actions/create-refund"),
        ("post", "/api/actions/refund-appeal"),
        ("get", "/api/actions/refund-evidence"),
    ],
)
def test_legacy_refund_endpoints_are_removed(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code in (404, 405)


def test_refund_evidence_upload_checks_file_signatures():
    from app.api.refund_evidence import _matches_signature

    assert _matches_signature("image/jpeg", b"\xff\xd8\xffpayload")
    assert _matches_signature("image/png", b"\x89PNG\r\n\x1a\npayload")
    assert _matches_signature("image/webp", b"RIFF\x00\x00\x00\x00WEBP")
    assert _matches_signature("video/mp4", b"\x00\x00\x00\x18ftypisom")
    assert not _matches_signature("image/png", b"not really a png")
    assert not _matches_signature("video/quicktime", b"")


def test_resume_endpoint_requires_existing_owned_conversation(client):
    response = client.post("/api/actions/resume", json={
        "user_id": "u1", "conversation_id": 3, "control_version": 0, "order_id": "1001",
    })

    assert response.status_code == 404
    assert response.json()["detail"] == "会话不存在"


def test_resume_endpoint_rejects_missing_conversation_before_streaming(client):
    response = client.post("/api/actions/resume", json={
        "user_id": "u1", "conversation_id": 3, "control_version": 0, "confirmed": False,
    })
    assert response.status_code == 404
    assert response.json()["detail"] == "会话不存在"


def test_resume_endpoint_requires_exactly_one_resume_value(client):
    response = client.post("/api/actions/resume", json={
        "user_id": "u1", "conversation_id": 3, "control_version": 0,
    })
    assert response.status_code == 400
