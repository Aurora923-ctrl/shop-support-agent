"""CLI:把 knowledge_chunks 里 pending 的块向量化写入 Milvus(幂等可重跑)。
运行:PYTHONPATH=. uv run python scripts/vectorize_kb.py"""
import asyncio

from app.db.base import engine
from app.gateway import shutdown as gateway_shutdown
from app.gateway import startup as gateway_startup
from app.kb import dualwrite, milvus_client


async def main() -> None:
    # 嵌入 httpx 单例由网关初始化(与 evals/baseline/eval_baseline.py 同模式)
    await gateway_startup()
    try:
        client = milvus_client.get_client()
        milvus_client.ensure_collection(client)
        n = await dualwrite.vectorize_pending(client)
        print(f"✅ 本次向量化 {n} 块;Milvus 现有 {milvus_client.count(client)} 条")
    finally:
        await gateway_shutdown()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
