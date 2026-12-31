"""共享 httpx.AsyncClient 单例:复用连接,生命周期由 FastAPI lifespan 管理。"""
import httpx

from app.gateway.config import profile_for
from app.gateway.transport import GovernanceTransport

_CLIENTS: dict[str, httpx.AsyncClient] = {}
_PURPOSES = ("chat", "embed", "rerank", "vision")


async def startup() -> None:
    """lifespan 启动调用:client 绑定事件循环,不能在 import 时创建。幂等,可重复调用。"""
    for purpose in _PURPOSES:
        if purpose in _CLIENTS:
            continue
        inner = httpx.AsyncHTTPTransport(retries=0)
        cfg = profile_for(purpose)
        transport = GovernanceTransport(inner, purpose, cfg)
        timeout = httpx.Timeout(
            connect=cfg.connect_timeout,
            read=cfg.read_timeout,
            write=cfg.read_timeout,
            pool=cfg.connect_timeout,
        )
        _CLIENTS[purpose] = httpx.AsyncClient(transport=transport, timeout=timeout)


async def shutdown() -> None:
    """lifespan 关闭调用:外部传入的 client 上层不会替我们关,必须自己释放。"""
    for client in _CLIENTS.values():
        await client.aclose()
    _CLIENTS.clear()


def get_http_client(purpose: str) -> httpx.AsyncClient:
    try:
        return _CLIENTS[purpose]
    except KeyError:
        raise RuntimeError(
            "网关未初始化,应在 FastAPI lifespan 调 gateway.startup()"
        ) from None
