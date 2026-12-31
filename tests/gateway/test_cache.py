"""阶段二 语义缓存单测:fakeredis 异步实现,零外部依赖、零 token。"""
import json

import httpx
import pytest
from fakeredis.aioredis import FakeRedis

from app.config import settings
from app.gateway import cache as cache_mod
from app.gateway.cache import (
    CACHE_MARK_HEADER,
    RedisCache,
    decode_entry,
    encode_entry,
    resolve_cache,
)
from app.core.llm import get_chat_model
from app.gateway.transport import GovernanceTransport


def _request(body: dict, headers: dict | None = None) -> httpx.Request:
    return httpx.Request(
        "POST", "https://upstream/v1/chat/completions",
        content=json.dumps(body).encode(), headers=headers or {},
    )


@pytest.fixture
async def fake_redis():
    client = FakeRedis()
    await cache_mod.init_cache(store=RedisCache(client=client))
    yield client
    await cache_mod.close_cache()


# ---------- 存储基础 ----------

async def test_store_roundtrip(fake_redis):
    store = RedisCache(client=fake_redis)
    await store.set("k", b"v", 10)
    assert await store.get("k") == b"v"


# ---------- 可缓存判定 / 安全边界 ----------

def test_chat_without_mark_not_cacheable():
    assert resolve_cache("chat", _request({"model": "m", "messages": []}))[0] is None


def test_chat_marked_cacheable():
    req = _request(
        {"model": "m", "messages": [{"role": "user", "content": "退货规则"}]},
        headers={CACHE_MARK_HEADER: "1"},
    )
    key, ttl = resolve_cache("chat", req)
    assert key and key.startswith("mewhelp:chat:")
    assert ttl == settings.cache_ttl_seconds


def test_streaming_not_cacheable():
    req = _request({"model": "m", "stream": True, "messages": []},
                   headers={CACHE_MARK_HEADER: "1"})
    assert resolve_cache("chat", req)[0] is None


def test_pii_not_cacheable():
    req = _request(
        {"model": "m",
         "messages": [{"role": "user", "content": "我手机号 13812345678"}]},
        headers={CACHE_MARK_HEADER: "1"},
    )
    assert resolve_cache("chat", req)[0] is None


def test_embed_default_cacheable():
    key, ttl = resolve_cache("embed", _request({"model": "emb", "input": ["你好"]}))
    assert key and key.startswith("mewhelp:embed:")
    assert ttl == settings.cache_embed_ttl_seconds


def test_key_stable_and_differentiates():
    base = {"model": "m", "messages": [{"role": "user", "content": "a"}]}
    k1 = resolve_cache("chat", _request(base, {CACHE_MARK_HEADER: "1"}))[0]
    k2 = resolve_cache("chat", _request(base, {CACHE_MARK_HEADER: "1"}))[0]
    assert k1 == k2
    changed = resolve_cache(
        "chat", _request({**base, "temperature": 0.9}, {CACHE_MARK_HEADER: "1"}))[0]
    assert changed != k1


# ---------- 序列化 ----------

def test_encode_decode_roundtrip():
    resp = httpx.Response(200, content=b'{"id":"x"}',
                          headers={"content-type": "application/json"})
    back = decode_entry(encode_entry(resp, resp.content))
    assert back.status_code == 200
    assert back.content == b'{"id":"x"}'


# ---------- 端到端:命中 + 标记剥离 ----------

class _CountingTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.calls = 0
        self.seen_headers: list[dict] = []

    async def handle_async_request(self, request):
        self.calls += 1
        self.seen_headers.append(dict(request.headers))
        return httpx.Response(200, content=b'{"ok":1}',
                              headers={"content-type": "application/json"})


async def test_transport_second_call_hits_and_strips_mark(fake_redis):
    inner = _CountingTransport()
    transport = GovernanceTransport(inner, "chat")
    body = json.dumps(
        {"model": "m", "messages": [{"role": "user", "content": "退货"}]}).encode()

    def make_request():
        return httpx.Request(
            "POST", "https://upstream/v1/chat/completions",
            content=body, headers={CACHE_MARK_HEADER: "1"},
        )

    r1 = await transport.handle_async_request(make_request())
    r2 = await transport.handle_async_request(make_request())

    assert inner.calls == 1                    # 第二次命中,零上游请求
    assert r1.content == r2.content == b'{"ok":1}'
    assert CACHE_MARK_HEADER not in inner.seen_headers[0]   # 标记头被剥离


# ---------- 标记头真正落到 ChatOpenAI(防 extra_headers 被塞进 model_kwargs 的坑) ----------

def test_cacheable_sets_default_header():
    m = get_chat_model(cacheable=True)
    assert m.default_headers is not None
    assert m.default_headers.get(CACHE_MARK_HEADER) == "1"


def test_not_cacheable_has_no_default_header():
    assert not get_chat_model(cacheable=False).default_headers
