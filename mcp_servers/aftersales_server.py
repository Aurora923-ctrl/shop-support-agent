"""售后 MCP Server(接入真实 MySQL 仓储,不再用随机数据)。
独立进程:PYTHONPATH=. uv run python mcp_servers/aftersales_server.py
工具:query_warranty(查在保)；退款进度查询已统一收口至图内确定性退款状态子流程。
MOCK_DELAY_SECONDS 同物流 Server,可注入延迟演示超时。"""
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

mcp = FastMCP("aftersales",
              host=os.environ.get("HOST", "127.0.0.1"),
              port=int(os.environ.get("PORT", "8102")))

_DELAY = float(os.environ.get("MOCK_DELAY_SECONDS", "0"))


@mcp.tool()
async def query_warranty(
    order_id: Annotated[str, Field(description="订单号,例如 1001")],
) -> dict:
    """查询某订单商品是否在保修期内(在保状态、到期日)。用于用户问保修/在保时。"""
    if _DELAY > 0:
        await asyncio.sleep(_DELAY)
    result = await shop.get_warranty(order_id)
    if result is None:
        return {"error": "没有找到该订单的保修信息", "code": "warranty_not_found"}
    result["policy_ref"] = "AS-POLICY-07"   # 内部政策编号,client 侧 formatter 剔除
    return result


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
