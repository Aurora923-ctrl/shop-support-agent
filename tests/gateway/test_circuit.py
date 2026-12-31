import asyncio

import pytest

from app.gateway.circuit import (
    CircuitBreaker,
    CircuitConfig,
    CircuitOpenError,
    CircuitRegistry,
    find_circuit_open_error,
)


def _config(**overrides):
    values = {
        "window_size": 4,
        "min_calls": 2,
        "failure_threshold": 0.5,
        "reset_timeout": 0.01,
        "half_open_max_calls": 1,
        "half_open_successes": 1,
    }
    values.update(overrides)
    return CircuitConfig(**values)


def test_closed_open_half_open_closed():
    breaker = CircuitBreaker("chat", "https://a.test", _config())
    breaker.acquire().failure()
    breaker.acquire().failure()
    assert breaker.state == breaker.OPEN

    with pytest.raises(CircuitOpenError):
        breaker.acquire()

    import time
    time.sleep(0.02)
    probe = breaker.acquire()
    assert breaker.state == breaker.HALF_OPEN
    probe.success()
    assert breaker.state == breaker.CLOSED


def test_half_open_probe_limit_and_release():
    breaker = CircuitBreaker("chat", "https://a.test", _config())
    breaker.acquire().failure()
    breaker.acquire().failure()
    import time
    time.sleep(0.02)

    permit = breaker.acquire()
    with pytest.raises(CircuitOpenError):
        breaker.acquire()
    permit.release()
    breaker.acquire().success()
    assert breaker.state == breaker.CLOSED


def test_registry_isolates_origins():
    registry = CircuitRegistry(_config())
    a = registry.get("chat", "https://a.test")
    b = registry.get("chat", "https://b.test")
    a.acquire().failure()
    a.acquire().failure()
    assert a.state == a.OPEN
    assert b.state == b.CLOSED


def test_finds_circuit_error_in_sdk_exception_chain():
    circuit_error = CircuitOpenError("chat", "https://a.test", 2)
    wrapped = RuntimeError("sdk wrapper")
    wrapped.__cause__ = circuit_error
    assert find_circuit_open_error(wrapped) is circuit_error


async def test_cancelled_probe_releases_capacity():
    breaker = CircuitBreaker("chat", "https://a.test", _config())
    breaker.acquire().failure()
    breaker.acquire().failure()
    import time
    time.sleep(0.02)

    async def probe():
        permit = breaker.acquire()
        try:
            await asyncio.sleep(10)
        finally:
            permit.release()

    task = asyncio.create_task(probe())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    breaker.acquire().success()
    assert breaker.state == breaker.CLOSED


async def test_open_error_survives_openai_sdk_wrapping(monkeypatch):
    import httpx
    from openai import APIConnectionError, AsyncOpenAI

    from app.gateway.transport import GovernanceTransport
    from app.gateway.transport import _origin

    registry = CircuitRegistry(_config(min_calls=1, reset_timeout=30))
    breaker = registry.get("chat", "https://upstream.test:443")
    breaker.acquire().failure()
    from app.gateway import transport as transport_mod
    monkeypatch.setattr(transport_mod, "circuits", registry)
    assert breaker.state == breaker.OPEN
    assert transport_mod.circuits.get(
        "chat", "https://upstream.test:443") is breaker
    assert _origin(httpx.Request("GET", "https://upstream.test/v1/models")) == (
        "https://upstream.test:443")
    transport = GovernanceTransport(
        httpx.MockTransport(lambda request: pytest.fail("upstream must not be called")),
        "chat",
    )
    client = httpx.AsyncClient(transport=transport)
    sdk = AsyncOpenAI(
        api_key="test",
        base_url="https://upstream.test/v1",
        http_client=client,
        max_retries=0,
    )
    try:
        with pytest.raises(APIConnectionError) as caught:
            await sdk.models.list()
        assert find_circuit_open_error(caught.value) is not None
    finally:
        await sdk.close()
