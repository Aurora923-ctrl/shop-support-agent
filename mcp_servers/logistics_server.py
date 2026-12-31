"""物流 MCP Server(接入真实 MySQL 仓储,不再用随机数据)。
独立进程:PYTHONPATH=. uv run python mcp_servers/logistics_server.py
MOCK_DELAY_SECONDS 仍可注入延迟,演示超时/重试/审计。
实装 mcp:FastMCP + run(transport="streamable-http"),路径默认 /mcp。"""
import asyncio
import os
import sys
from pathlib import Path
from typing import Annotated

# 脚本独立运行时 sys.path[0] 是 mcp_servers/,补项目根以便 import app
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from app.db import shop_repository as shop

mcp = FastMCP("logistics",
              host=os.environ.get("HOST", "127.0.0.1"),
              port=int(os.environ.get("PORT", "8101")))

_DELAY = float(os.environ.get("MOCK_DELAY_SECONDS", "0"))


@mcp.tool()
async def query_logistics(
    tracking_no: Annotated[str, Field(description="物流单号(形如 SF 开头),需先用 query_order 查订单拿到该单号")],
) -> dict:
    """用物流单号(tracking_no)查询物流状态、当前位置和轨迹。用于用户询问物流/快递到哪了时。
    物流单号不是订单号,需先用 query_order 查订单拿到 tracking_no,再调用本工具。"""
    if _DELAY > 0:
        await asyncio.sleep(_DELAY)
    result = await shop.get_logistics(tracking_no)
    if result is None:
        # 单号不存在/无轨迹时显式报错,不返回伪造轨迹
        return {"error": "没有找到该物流单号的轨迹", "code": "logistics_not_found"}
    result["carrier_code"] = "SF-EXP-01"   # 内部承运商编码,client 侧 formatter 剔除
    return result


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
