import pytest

from app.config import settings
from tests.security.test_auth import auth_client, login


ADMIN_READS = [
    "/api/review/queue",
    "/api/topics/distribution",
    "/api/acceptance/overview",
    "/api/kb/overview",
    "/api/rag-eval/overview",
    "/api/observability/overview",
    "/api/admin/overview",
    "/api/jobs",
]

ADMIN_WRITES = [
    ("/api/review/1/reject", None),
    ("/api/acceptance/classify", {"text": "客服权限测试"}),
    ("/api/kb/preview", {"text": "客服权限测试"}),
    ("/api/rag-eval/faith-cases/1/status",
     {"status": "已解决", "resolution": "权限边界测试"}),
    ("/api/jobs/kb-ingest", None),
]

ADMIN_PAGES = [
    "/admin",
    "/kb",
    "/rag-eval",
    "/review",
    "/observability",
    "/topics",
    "/topics/questions",
    "/acceptance",
    "/acceptance/eval",
    "/acceptance/data",
    "/acceptance/errors",
]


def _write_headers(client):
    csrf = client.get("/api/auth/me").json()["csrf_token"]
    return {
        "Origin": settings.allowed_origins.split(",")[0],
        "X-CSRF-Token": csrf,
    }


@pytest.mark.parametrize("path", ADMIN_READS)
def test_customer_is_denied_read_routes_for_every_admin_router(auth_client, path):
    login(auth_client)
    assert auth_client.get(path).status_code == 403


@pytest.mark.parametrize(("path", "body"), ADMIN_WRITES)
def test_customer_is_denied_write_routes_for_admin_routers(auth_client, path, body):
    login(auth_client)
    response = auth_client.post(
        path, headers=_write_headers(auth_client), json=body,
    )
    assert response.status_code == 403


@pytest.mark.parametrize("path", ADMIN_PAGES)
def test_customer_cannot_load_admin_pages(auth_client, path):
    login(auth_client)
    assert auth_client.get(path).status_code == 403


def test_admin_can_read_each_admin_router(auth_client):
    login(auth_client, "admin", "admin-password")
    for path in ADMIN_READS:
        response = auth_client.get(path)
        assert response.status_code == 200, (path, response.status_code, response.text)


def test_admin_can_write_to_non_destructive_admin_endpoints(auth_client):
    login(auth_client, "admin", "admin-password")
    headers = _write_headers(auth_client)
    response = auth_client.post(
        "/api/kb/preview", headers=headers,
        json={"text": "普通客服权限验证用的知识片段"},
    )
    assert response.status_code == 200
