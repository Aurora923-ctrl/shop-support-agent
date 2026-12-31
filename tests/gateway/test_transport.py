"""GovernanceTransport 治理逻辑:零 token、确定性,用 MockTransport 注入故障。"""
import httpx
import pytest

from app.gateway.metrics import metrics
from app.gateway.circuit import CircuitConfig, CircuitRegistry
from app.gateway import transport as transport_mod
from tests.gateway.conftest import make_request


async def test_retry_then_success(make_transport):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503) if len(calls) < 3 else httpx.Response(200, json={"ok": True})

    transport, _ = make_transport(handler, max_retries=3)
    resp = await transport.handle_async_request(make_request())
    await resp.aread()

    assert resp.status_code == 200
    assert len(calls) == 3
    snap = metrics.snapshot()
    assert snap["counts"]["chat.total"] == 1
    assert snap["counts"]["chat.ok"] == 1
    assert snap["counts"]["chat.retries"] == 2


async def test_all_fail_returns_error_response(make_transport):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    transport, _ = make_transport(handler, max_retries=2)
    resp = await transport.handle_async_request(make_request())
    await resp.aread()

    assert resp.status_code == 500
    assert len(calls) == 3                      # attempt 0,1,2,最后一次直接返回错误响应
    snap = metrics.snapshot()
    assert snap["counts"]["chat.fail"] == 1
    assert snap["counts"]["chat.retries"] == 2


async def test_retry_after_header_preferred(make_transport, monkeypatch):
    sleeps = []

    async def _fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("app.gateway.transport.anyio.sleep", _fake_sleep)
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200)

    # backoff_base 故意设大:若没采用 Retry-After,记录的延迟会是 5 而不是 0
    transport, _ = make_transport(handler, max_retries=2, backoff_base=5, backoff_max=10)
    resp = await transport.handle_async_request(make_request())

    assert resp.status_code == 200
    assert len(sleeps) == 1
    assert sleeps[0] == 0


async def test_streaming_error_is_not_retried(make_transport):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503)

    transport, _ = make_transport(handler, max_retries=3)
    resp = await transport.handle_async_request(make_request(stream=True))

    assert resp.status_code == 503
    assert len(calls) == 1                      # 流式响应头返回后不重试
    assert metrics.snapshot()["counts"]["chat.retries"] == 0


async def test_transport_error_is_retried(make_transport):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200)

    transport, _ = make_transport(handler, max_retries=2)
    resp = await transport.handle_async_request(make_request())

    assert resp.status_code == 200
    assert len(calls) == 2
    assert metrics.snapshot()["counts"]["chat.retries"] == 1


async def test_permanent_4xx_not_retried(make_transport):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400)

    transport, _ = make_transport(handler, max_retries=3)
    resp = await transport.handle_async_request(make_request())

    assert resp.status_code == 400
    assert len(calls) == 1


async def test_deadline_timeout_raises(make_transport):
    import anyio

    async def slow_handler(request):
        await anyio.sleep(0.2)                   # 比 total_timeout 还慢
        return httpx.Response(200)

    transport, _ = make_transport(slow_handler, max_retries=2, total_timeout=0.05)

    with pytest.raises(httpx.TimeoutException):
        await transport.handle_async_request(make_request())


async def test_deadline_covers_response_body(make_transport):
    import anyio

    class SlowBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            await anyio.sleep(0.1)
            yield b"late"

        async def aclose(self):
            return None

    transport, _ = make_transport(
        lambda request: httpx.Response(200, stream=SlowBody()),
        max_retries=0, total_timeout=0.03, read_timeout=0.2,
    )
    response = await transport.handle_async_request(make_request())

    with pytest.raises(httpx.ReadTimeout):
        await response.aread()
    assert metrics.snapshot()["counts"]["chat.fail"] == 1


async def test_circuit_opens_after_final_failure_and_rejects_without_network(
        make_transport, monkeypatch):
    registry = CircuitRegistry(CircuitConfig(
        window_size=2, min_calls=1, failure_threshold=1.0,
        reset_timeout=30, half_open_max_calls=1, half_open_successes=1,
    ))
    monkeypatch.setattr(transport_mod, "circuits", registry)
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503)

    transport, _ = make_transport(handler, max_retries=0)
    from app.gateway.circuit import CircuitOpenError
    with pytest.raises(CircuitOpenError):
        await transport.handle_async_request(make_request())
    assert len(calls) == 1

    with pytest.raises(CircuitOpenError):
        await transport.handle_async_request(make_request())
    assert len(calls) == 1
    assert metrics.snapshot()["counts"]["chat.circuit_rejected"] == 1


async def test_permanent_4xx_does_not_count_as_circuit_failure(
        make_transport, monkeypatch):
    registry = CircuitRegistry(CircuitConfig(min_calls=1))
    monkeypatch.setattr(transport_mod, "circuits", registry)
    transport, _ = make_transport(lambda request: httpx.Response(401), max_retries=0)

    response = await transport.handle_async_request(make_request())

    assert response.status_code == 401
    assert registry.get("chat", "http://upstream:80").state == "closed"


async def test_circuit_registry_failure_fails_open(make_transport, monkeypatch):
    class BrokenRegistry:
        def get(self, purpose, origin):
            raise RuntimeError("registry unavailable")

    monkeypatch.setattr(transport_mod, "circuits", BrokenRegistry())
    calls = []
    transport, _ = make_transport(
        lambda request: (calls.append(request), httpx.Response(200))[1],
        max_retries=0,
    )

    response = await transport.handle_async_request(make_request())

    assert response.status_code == 200
    assert len(calls) == 1
