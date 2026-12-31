"""共享 client 单例的生命周期与入口校验。"""
import httpx
import pytest

from app.gateway import get_http_client, shutdown, startup


async def test_lifecycle():
    await shutdown()                            # 确保从干净状态开始
    await startup()

    assert isinstance(get_http_client("chat"), httpx.AsyncClient)
    assert isinstance(get_http_client("embed"), httpx.AsyncClient)
    assert isinstance(get_http_client("rerank"), httpx.AsyncClient)

    await shutdown()
    with pytest.raises(RuntimeError):
        get_http_client("chat")


async def test_startup_is_idempotent():
    await startup()
    first = get_http_client("chat")
    await startup()                             # 重复启动不重建已有 client
    assert get_http_client("chat") is first
    await shutdown()


async def test_unknown_purpose_raises():
    await startup()
    with pytest.raises(RuntimeError):
        get_http_client("nonexistent")
    await shutdown()
