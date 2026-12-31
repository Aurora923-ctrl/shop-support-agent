"""飞轮批处理:扫问题池未归并条目 → 标准化+查重 → 待审队列。
运行:make flywheel(需 mysql + 聊天上游在线)。定时跑给 cron 示例:
  */30 * * * * cd /path/to/mewhelp && make flywheel >> log/flywheel.log 2>&1
"""
import asyncio
import sys

from app.core.flywheel import process_pending
from app.gateway import shutdown as gateway_shutdown, startup as gateway_startup


async def main():
    await gateway_startup()  # 独立脚本不走 FastAPI lifespan,手动初始化网关
    try:
        stats = await process_pending(limit=200)
    finally:
        await gateway_shutdown()
    print(f"本轮处理 {stats['processed']} 条:新建缺口 {stats['created']},"
          f"归并 {stats['merged']},跳过待重试 {stats['skipped']}")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()) or 0)
