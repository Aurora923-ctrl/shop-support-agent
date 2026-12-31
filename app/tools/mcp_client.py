"""MCP Client:MultiServerMCPClient 多 Server 接入,现问现拿(每次现拉工具清单,
adapters 每次调用新建 session——Server 侧加工具,客服系统不重启即可见)。
权限/格式化只认我们侧:Server 自报的用途描述仅供模型参考,能不能调按 registry.WRITE_TOOLS。"""
import asyncio
import logging
import time

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import settings
from app.tools import registry
from app.tools.registry import ToolSpec

logger = logging.getLogger(__name__)


def _translate(mapping: dict[str, str], code):
    return mapping.get(code, code)


def _fmt_logistics(d: dict) -> dict:
    return {"tracking_no": d.get("tracking_no"),
            "status": _translate({"PICKED_UP": "已揽件", "IN_TRANSIT": "运输中",
                                  "DELIVERING": "派送中", "DELIVERED": "已签收"}, d.get("status_code")),
            "current_city": d.get("current_city"), "trace": d.get("trace")}


def _fmt_warranty(d: dict) -> dict:
    return {"order_id": d.get("order_id"),
            "warranty": _translate({"IN_WARRANTY": "在保", "EXPIRED": "已过保"}, d.get("warranty_code")),
            "warranty_until": d.get("warranty_until")}


# 结果格式化我们侧登记(挑回答用得上的字段 + 内部枚举码翻人话);未登记的 MCP 工具透传
FORMATTERS = {"query_logistics": _fmt_logistics, "query_warranty": _fmt_warranty}

_client: MultiServerMCPClient | None = None

# 工具清单缓存:把"现问现拿"改为带 TTL 的进程内缓存,避免每个 agent 节点重复现拉。
_spec_cache: list[ToolSpec] | None = None
_spec_cache_ts: float = 0.0
_spec_lock: asyncio.Lock | None = None


def _connections() -> dict:
    return {
        "logistics": {"transport": "streamable_http", "url": settings.mcp_logistics_url},
        "aftersales": {"transport": "streamable_http", "url": settings.mcp_aftersales_url},
    }


def get_client() -> MultiServerMCPClient:
    global _client
    if _client is None:
        # handle_tool_errors=False:工具错误抛 ToolException,由执行引擎统一分诊/回灌
        _client = MultiServerMCPClient(_connections(), handle_tool_errors=False)
    return _client


async def _get_tools_of(*, server_name: str):
    """薄壳:单测 monkeypatch 锚点。"""
    return await get_client().get_tools(server_name=server_name)


async def _fetch_specs_uncached() -> list[ToolSpec]:
    """真正现拉:逐台 server 拉清单,单台不可达/假死则告警跳过,不拖垮本轮对话。"""
    specs: list[ToolSpec] = []
    for server in _connections():
        try:
            # 我们侧超时封顶:连接拒绝会快速失败,但 Server 假死(TCP 接了不回话)只受 adapters
            # 默认超时保护——现问现拿每步都拉清单,最坏延迟必须封住
            tools = await asyncio.wait_for(_get_tools_of(server_name=server),
                                           timeout=settings.mcp_tool_timeout)
        except Exception as e:  # noqa: BLE001 单台不可达/假死:告警+跳过,不拖垮本轮对话
            logger.warning("MCP Server「%s」不可达,本轮跳过其工具:%s", server, type(e).__name__)
            continue
        for t in tools:
            specs.append(registry.spec_from_langchain_tool(
                t, source="mcp", mcp_server=server, format_result=FORMATTERS.get(t.name)))
    return specs


def _get_spec_lock() -> asyncio.Lock:
    """惰性创建锁(模块级 Lock 在无事件循环时创建可能绑定旧循环)。"""
    global _spec_lock
    if _spec_lock is None:
        _spec_lock = asyncio.Lock()
    return _spec_lock


async def fetch_mcp_specs() -> list[ToolSpec]:
    """带 TTL 缓存的工具清单入口(registry.get_all_specs 调用的就是它)。

    - TTL 内直接返回缓存,避免每个节点重复现拉(单次约 2 秒);
    - 过期时加锁并 double-check,防止高并发下缓存击穿(多个协程同时现拉);
    - 刷新异常或结果为空但有旧缓存时,沿用旧缓存,不让工具因瞬时故障全丢。
    settings.mcp_spec_cache_ttl=0 时关闭缓存,回到"现问现拿"。
    """
    ttl = settings.mcp_spec_cache_ttl
    if ttl <= 0:
        return await _fetch_specs_uncached()

    global _spec_cache, _spec_cache_ts
    now = time.monotonic()
    if _spec_cache is not None and (now - _spec_cache_ts) < ttl:
        return list(_spec_cache)

    async with _get_spec_lock():
        # 拿到锁后 double-check:可能已被其他协程刷新
        now = time.monotonic()
        if _spec_cache is not None and (now - _spec_cache_ts) < ttl:
            return list(_spec_cache)
        try:
            fresh = await _fetch_specs_uncached()
        except Exception:
            if _spec_cache is not None:
                logger.warning("MCP 清单刷新异常,沿用旧缓存(%d 个工具)", len(_spec_cache))
                return list(_spec_cache)
            raise
        # 两台都不可达时 uncached 会返回空列表:有旧缓存就不用空结果覆盖
        if not fresh and _spec_cache is not None:
            logger.warning("MCP 清单刷新结果为空,沿用旧缓存(%d 个工具)", len(_spec_cache))
            return list(_spec_cache)
        _spec_cache, _spec_cache_ts = fresh, now
        return list(fresh)
