import json

import pytest

from app.api import health
from app.main import app


def test_health_routes_are_public():
    paths = set()
    for route in app.routes:
        if hasattr(route, "path"):
            paths.add(route.path)
        original = getattr(route, "original_router", None)
        if original is not None:
            paths.update(item.path for item in original.routes)
    assert {"/health/live", "/health/ready"} <= paths


@pytest.mark.asyncio
async def test_liveness_does_not_probe_dependencies():
    assert await health.liveness() == {"status": "alive"}


@pytest.mark.asyncio
async def test_readiness_reports_milvus_as_partial_degradation(monkeypatch):
    async def fake_status():
        return {
            "mysql": {"status": "ok"},
            "redis": {"status": "ok"},
            "milvus": {"status": "timeout"},
        }

    monkeypatch.setattr(health, "_dependency_status", fake_status)
    response = await health.readiness()
    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["status"] == "degraded"
    assert body["dependencies"]["milvus"]["status"] == "timeout"


@pytest.mark.asyncio
async def test_readiness_returns_503_when_auth_dependency_is_down(monkeypatch):
    async def fake_status():
        return {
            "mysql": {"status": "ok"},
            "redis": {"status": "unavailable"},
            "milvus": {"status": "ok", "detail": "collection_ready"},
        }

    monkeypatch.setattr(health, "_dependency_status", fake_status)
    response = await health.readiness()
    assert response.status_code == 503
    assert json.loads(response.body)["status"] == "unavailable"


@pytest.mark.asyncio
async def test_readiness_blocks_text_to_sql_when_dedicated_database_is_unavailable(monkeypatch):

    async def fake_status():
        return {
            "mysql": {"status": "ok"},
            "redis": {"status": "ok"},
            "milvus": {"status": "ok"},
            "presales_sql": {"status": "unavailable"},
        }

    monkeypatch.setattr(health, "_dependency_status", fake_status)
    response = await health.readiness()
    assert response.status_code == 503
    body = json.loads(response.body)
    assert body["status"] == "unavailable"
    assert body["dependencies"]["presales_sql"]["status"] == "unavailable"


@pytest.mark.asyncio
async def test_presales_readiness_uses_its_separate_timeout_budget(monkeypatch):
    monkeypatch.setattr(health.settings, "health_check_timeout_seconds", 0.001)
    monkeypatch.setattr(health.settings, "presales_sql_ready_timeout_ms", 1000)

    async def quick():
        return None

    async def slower_presales():
        import asyncio
        await asyncio.sleep(0.02)

    monkeypatch.setattr(health, "_check_mysql", quick)
    monkeypatch.setattr(health, "_check_redis", quick)
    monkeypatch.setattr(health, "_check_milvus", quick)
    monkeypatch.setattr(health, "_check_presales_sql", slower_presales)
    dependencies = await health._dependency_status()
    assert dependencies["presales_sql"]["status"] == "ok"
