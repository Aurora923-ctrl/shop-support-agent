"""进程存活与依赖就绪探针。

live 只回答进程是否还活着；ready 才检查接流量所需的依赖。
Milvus 是知识问答的可降级依赖，单独故障时返回 degraded，不把整个实例摘掉。
"""
import asyncio
import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import settings
from app.db import base as db
from app.db import presales_sql_repository
from app.gateway.cache import get_store
from app.kb import milvus_client

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


async def _probe(name: str, check, timeout_seconds: float | None = None) -> dict:
    try:
        value = await asyncio.wait_for(
            check(), timeout=(timeout_seconds or settings.health_check_timeout_seconds))
        result = {"status": "ok"}
        if value is not None:
            result["detail"] = value
        return result
    except asyncio.TimeoutError:
        return {"status": "timeout"}
    except Exception as exc:
        logger.warning("health probe failed dependency=%s error=%s",
                       name, type(exc).__name__)
        return {"status": "unavailable", "error": type(exc).__name__}


async def _check_mysql() -> None:
    async with db.engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


async def _check_presales_sql() -> None:
    await presales_sql_repository.check_ready()


async def _check_redis() -> None:
    store = get_store()
    if store is None:
        raise RuntimeError("redis_not_initialized")
    ping = getattr(store, "ping", None)
    if ping is not None:
        await ping()
    else:
        # 兼容测试替身和旧 CacheStore 实现。
        await store.get("__health__")


async def _check_milvus() -> str:
    def work():
        client = milvus_client.get_client()
        return client.has_collection(milvus_client.COLLECTION)

    has_collection = await asyncio.wait_for(
        milvus_client.acall(work),
        timeout=settings.health_check_timeout_seconds,
    )
    return "collection_ready" if has_collection else "collection_missing"


async def _dependency_status() -> dict[str, dict]:
    checks = {
        "mysql": _probe("mysql", _check_mysql),
        "redis": _probe("redis", _check_redis),
        "milvus": _probe("milvus", _check_milvus),
    }
    checks["presales_sql"] = _probe(
        "presales_sql", _check_presales_sql,
        timeout_seconds=settings.presales_sql_ready_timeout_ms / 1000 + 1,
    )
    results = await asyncio.gather(*checks.values())
    dependencies = dict(zip(checks, results))
    milvus = dependencies["milvus"]
    if milvus.get("status") == "ok" and milvus.get("detail") == "collection_missing":
        milvus = {**milvus, "status": "degraded"}
        dependencies["milvus"] = milvus
    return dependencies


@router.get("/health/live")
async def liveness() -> dict:
    return {"status": "alive"}


@router.get("/health/ready")
async def readiness() -> JSONResponse:
    dependencies = await _dependency_status()
    critical = any(
        dependencies[name]["status"] != "ok"
        for name in ("mysql", "redis", "presales_sql")
        if name in dependencies
    )
    milvus_degraded = dependencies["milvus"]["status"] != "ok"
    status = "unavailable" if critical else "degraded" if milvus_degraded else "ready"
    code = 503 if critical else 200
    return JSONResponse(
        status_code=code,
        content={"status": status, "dependencies": dependencies},
    )
