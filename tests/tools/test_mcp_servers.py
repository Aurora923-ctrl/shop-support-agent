"""MCP Server 集成测试:真起子进程 → adapters client 列工具 + 真调。
连不上视为环境问题直接 fail(两台 MCP Server 为必需依赖,不 skip)。"""
import os
import pathlib
import socket
import subprocess
import sys
import time

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def _wait_port(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket() as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise RuntimeError(f"MCP Server 端口 {port} 在 {timeout}s 内未就绪")


@pytest.fixture(scope="module")
def mcp_procs():
    p1 = subprocess.Popen([sys.executable, str(_ROOT / "mcp_servers/logistics_server.py")],
                          env={**os.environ, "PORT": "18101"})
    p2 = subprocess.Popen([sys.executable, str(_ROOT / "mcp_servers/aftersales_server.py")],
                          env={**os.environ, "PORT": "18102"})
    try:
        _wait_port(18101)
        _wait_port(18102)
        yield
    finally:
        p1.terminate()
        p2.terminate()
        p1.wait(timeout=5)
        p2.wait(timeout=5)


def _client() -> MultiServerMCPClient:
    return MultiServerMCPClient({
        "logistics": {"transport": "streamable_http", "url": "http://127.0.0.1:18101/mcp"},
        "aftersales": {"transport": "streamable_http", "url": "http://127.0.0.1:18102/mcp"},
    }, handle_tool_errors=False)


async def test_list_tools_three_essentials(mcp_procs):
    tools = await _client().get_tools()
    by = {t.name: t for t in tools}
    assert set(by) == {"query_logistics", "query_warranty"}
    for t in by.values():
        assert t.description                                   # 用途描述
        schema = t.args_schema if isinstance(t.args_schema, dict) else t.args_schema.model_json_schema()
        assert schema.get("properties")                        # JSON Schema 参数定义:三样齐


def _text_of(result) -> str:
    """adapters 返回内容块列表 [{"type":"text","text":...,"id":lc_随机}],块 id 每次不同,
    比稳定性只看文本载荷。"""
    if isinstance(result, list):
        return "\n".join(b.get("text", "") for b in result if isinstance(b, dict))
    return str(result)


async def test_invoke_logistics_returns_real_tracking(mcp_procs):
    tools = {t.name: t for t in await _client().get_tools(server_name="logistics")}
    tracking = "SF1001000001"   # 种子里真实存在的物流单号(开发库)
    r1 = await tools["query_logistics"].ainvoke({"tracking_no": tracking})
    r2 = await tools["query_logistics"].ainvoke({"tracking_no": tracking})
    text1, text2 = _text_of(r1), _text_of(r2)
    assert text1 == text2                                        # 真实库结果稳定
    assert "status_code" in text1 and tracking in text1          # 内部枚举码 + 单号都在


async def test_invoke_aftersales_tools_match_seed(mcp_procs):
    after = {t.name: t for t in await _client().get_tools(server_name="aftersales")}
    # 1001:智能猫砂盆保修12月,2026-03-01 下单 → 2027-03-01 到期,当前在保
    warranty = _text_of(await after["query_warranty"].ainvoke({"order_id": "1001"}))
    assert "warranty_code" in warranty and "IN_WARRANTY" in warranty


async def test_unknown_tracking_and_order_report_error(mcp_procs):
    logistics = {t.name: t for t in await _client().get_tools(server_name="logistics")}
    r = _text_of(await logistics["query_logistics"].ainvoke({"tracking_no": "SF999"}))
    assert "logistics_not_found" in r                            # 不伪造轨迹
    after = {t.name: t for t in await _client().get_tools(server_name="aftersales")}
    w = _text_of(await after["query_warranty"].ainvoke({"order_id": "999999"}))
    assert "warranty_not_found" in w
