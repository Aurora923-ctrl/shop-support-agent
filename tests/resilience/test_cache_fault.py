"""Redis 故障降级:缓存读写在连接层抛异常时,transport 吞掉异常、跳过缓存,
主请求仍正常走上游返回。证明 transport.py 的 try/except 容错在真实连接故障下生效。

注意区别于 tests/gateway/test_cache.py:后者用 fakeredis 测正常缓存逻辑,
这里注入「会抛连接异常的 store」,验证 Redis 进程不可用时不阻塞业务。
"""
import json

import httpx
import pytest

from app.gateway import cache as cache_mod
from app.gateway.cache import CACHE_MARK_HEADER
from app.gateway.transport import GovernanceTransport


class _FaultyStore:
    """模拟 Redis 进程不可用:在指定操作上抛连接异常。"""

    def __init__(self, fail_on: str):
        self.fail_on = fail_on
        self.set_calls = 0

    async def get(self, key):
        if self.fail_on == "get":
            raise ConnectionError("Redis 拒绝连接")
        return None

    async def set(self, key, value, ttl):
        self.set_calls += 1
        if self.fail_on == "set":
            raise ConnectionError("Redis 写入失败")

    async def ping(self):
        return False

    async def close(self):
        pass


class _CountingTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.calls = 0

    async def handle_async_request(self, request):
        self.calls += 1
        return httpx.Response(200, content=b'{"ok":1}',
                              headers={"content-type": "application/json"})


def _marked_request():
    return httpx.Request(
        "POST", "https://upstream/v1/chat/completions",
        content=json.dumps({"model": "m", "messages": [{"role": "user", "content": "退货规则"}]}).encode(),
        headers={CACHE_MARK_HEADER: "1"},
    )


@pytest.fixture
async def _cleanup_store():
    yield
    await cache_mod.close_cache()


async def test_redis_get_failure_skips_cache_and_still_returns(_cleanup_store):
    """读缓存抛异常:跳过缓存走上游,正常返回,不抛给用户。"""
    await cache_mod.init_cache(store=_FaultyStore("get"))
    inner = _CountingTransport()
    transport = GovernanceTransport(inner, "chat")

    resp = await transport.handle_async_request(_marked_request())

    assert resp.status_code == 200 and resp.content == b'{"ok":1}'
    assert inner.calls == 1                 # 缓存未命中(故障被吞),确实回源了一次


async def test_redis_set_failure_does_not_block_response(_cleanup_store):
    """回填缓存抛异常:不影响已经成功的上游响应。"""
    store = _FaultyStore("set")
    await cache_mod.init_cache(store=store)
    inner = _CountingTransport()
    transport = GovernanceTransport(inner, "chat")

    resp = await transport.handle_async_request(_marked_request())

    assert resp.status_code == 200 and resp.content == b'{"ok":1}'
    assert store.set_calls == 1             # 确实尝试回填,只是失败被吞
    assert inner.calls == 1
