"""阶段二 语义缓存:Redis 集中式实现。

- CacheStore 抽象:只定义 get/set/close,将来换实现(进程内/其他厂商)不影响 transport;
- RedisCache:redis-py 异步客户端,连接池,生命周期挂 gateway lifespan;
- 安全边界:chat 答案默认不缓存,需上层显式标记头;流式/写操作不缓存;PII 命中不缓存;
  嵌入结果确定性强、无用户身份,默认缓存且给更长 TTL。
"""
import hashlib
import json
import logging
import re
from typing import Protocol

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# 上层显式标记可缓存的请求头;transport 识别后须剥离,不转发给上游
CACHE_MARK_HEADER = "x-gateway-cache"

# 请求体里不参与生成结果、不该进 key 的字段
_IGNORE_FIELDS = {"stream", "stream_options", "user", "extra_headers", "extra_body"}

# PII 简单正则:命中则不缓存(即便走了只读标记,通用问答里也可能粘贴个人信息)
_PII_PATTERNS = (
    re.compile(r"1[3-9]\d{9}"),              # 手机号
    re.compile(r"\d{17}[\dXx]"),             # 身份证号
    re.compile(r"\d{12,19}"),                # 银行卡/长串数字
)


class CacheStore(Protocol):
    async def get(self, key: str) -> bytes | None: ...
    async def set(self, key: str, value: bytes, ttl: int) -> None: ...
    async def ping(self) -> bool: ...
    async def close(self) -> None: ...


class RedisCache:
    """redis.asyncio 封装。允许注入 client 以便 fakeredis 单测。"""

    def __init__(self, client=None, url: str | None = None):
        if client is not None:
            self._redis = client
        else:
            from redis.asyncio import Redis

            self._redis = Redis.from_url(url or settings.redis_url)

    async def get(self, key: str) -> bytes | None:
        return await self._redis.get(key)

    async def ping(self) -> bool:
        return bool(await self._redis.ping())

    async def set(self, key: str, value: bytes, ttl: int) -> None:
        await self._redis.set(key, value, ex=ttl)

    async def close(self) -> None:
        await self._redis.aclose()


# ---------- 单例管理(由 gateway lifespan 调用) ----------

_STORE: RedisCache | None = None


async def init_cache(store: CacheStore | None = None) -> None:
    """启动时创建 Redis 连接。可注入 store(fakeredis 测试用)。幂等。"""
    global _STORE
    if _STORE is None:
        _STORE = store or RedisCache(url=settings.redis_url)


async def close_cache() -> None:
    global _STORE
    if _STORE is not None:
        await _STORE.close()
        _STORE = None


def get_store() -> CacheStore | None:
    """未初始化时返回 None,transport 据此跳过缓存(优雅降级,不阻断业务)。"""
    return _STORE


# ---------- key 与序列化 ----------

def _canonical_key(purpose: str, canon: dict) -> str:
    body = json.dumps(canon, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return f"{settings.cache_key_prefix}:{purpose}:{digest}"


def _contains_pii(raw: bytes) -> bool:
    text = raw.decode("utf-8", errors="ignore")
    return any(p.search(text) for p in _PII_PATTERNS)


def _parse_body(request: httpx.Request) -> dict | None:
    try:
        return json.loads(request.content)
    except (ValueError, TypeError):
        return None


def resolve_cache(purpose: str, request: httpx.Request) -> tuple[str | None, int]:
    """判定请求是否可缓存,返回 (cache_key, ttl);不可缓存时 key 为 None。

    - chat:必须带标记头,且非流式、无 PII;
    - embed:只读确定性结果,默认缓存,TTL 更长。
    """
    body = _parse_body(request)
    if body is None:
        return None, 0

    if purpose == "chat":
        marked = request.headers.get(CACHE_MARK_HEADER) is not None
        if not marked or body.get("stream") or _contains_pii(request.content):
            return None, 0
        canon = {k: v for k, v in body.items() if k not in _IGNORE_FIELDS}
        return _canonical_key("chat", canon), settings.cache_ttl_seconds

    if purpose == "embed":
        canon = {"model": body.get("model"), "input": body.get("input")}
        return _canonical_key("embed", canon), settings.cache_embed_ttl_seconds

    return None, 0


def encode_entry(response: httpx.Response, body: bytes) -> bytes:
    """把成功响应(状态码 + body + 必要 header)序列化成可存 Redis 的字节。"""
    keep = {k: v for k, v in response.headers.items()
            if k.lower() in ("content-type",)}
    return json.dumps(
        {"s": response.status_code, "b": body.decode("utf-8", errors="replace"),
         "h": keep},
        ensure_ascii=False,
    ).encode("utf-8")


def decode_entry(raw: bytes) -> httpx.Response:
    data = json.loads(raw)
    return httpx.Response(
        data["s"], content=data["b"].encode("utf-8"), headers=data.get("h", {}),
    )
