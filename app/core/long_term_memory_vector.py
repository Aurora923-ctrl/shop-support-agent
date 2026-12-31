"""长期记忆 Milvus 向量层：独立集合 user_episodic_memories，强制按 user_id 标量过滤。

不污染现有 knowledge 集合（app/kb/milvus_client.py），只复用其 thread-local client 与专用线程池。
"""

from __future__ import annotations

import logging
import math
import time

from pymilvus import DataType, MilvusClient

from app.config import settings
from app.core import embeddings
from app.kb import milvus_client

logger = logging.getLogger(__name__)

_OUTPUT_FIELDS = ["user_id", "conversation_id", "episode_type", "summary", "created_ts"]


def _escape_filter_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _user_filter(user_id: str) -> str:
    uid = (user_id or "").strip()
    if not uid:
        raise ValueError("user_id is required for tenant-isolated memory search")
    return f'user_id == "{_escape_filter_value(uid)}"'


def ensure_memory_collection(
    client: MilvusClient,
    collection: str | None = None,
) -> None:
    """幂等建表 user_episodic_memories：dense(COSINE) + user_id 标量隔离字段。"""
    col = collection or settings.ltm_milvus_collection
    if client.has_collection(col):
        client.load_collection(col)
        return
    schema = client.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("user_id", DataType.VARCHAR, max_length=64)
    schema.add_field("conversation_id", DataType.INT64)
    schema.add_field("episode_type", DataType.VARCHAR, max_length=32)
    schema.add_field("summary", DataType.VARCHAR, max_length=2048)
    schema.add_field("created_ts", DataType.INT64)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=milvus_client.DIM)

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
    client.create_collection(col, schema=schema, index_params=index_params)
    client.load_collection(col)


def _time_decay_factor(created_ts: int, now_ts: float, half_life_days: float) -> float:
    if created_ts <= 0 or half_life_days <= 0:
        return 1.0
    age_days = max(0.0, (now_ts - created_ts) / 86400.0)
    return math.pow(0.5, age_days / half_life_days)


def _sync_upsert(row: dict, collection: str) -> None:
    client = milvus_client.get_client()
    ensure_memory_collection(client, collection)
    client.upsert(collection, [row])


def _sync_search(
    user_id: str,
    vector: list[float],
    top_k: int,
    collection: str,
) -> list[dict]:
    client = milvus_client.get_client()
    ensure_memory_collection(client, collection)
    expr = _user_filter(user_id)
    # 适当多召回再按时间衰减重排
    recall_k = max(top_k * 2, top_k)
    res = client.search(
        collection,
        data=[vector],
        anns_field="dense",
        limit=recall_k,
        output_fields=_OUTPUT_FIELDS,
        search_params={"metric_type": "COSINE"},
        filter=expr,
    )
    now_ts = time.time()
    half_life = settings.ltm_time_decay_half_life_days
    hits: list[dict] = []
    for item in (res[0] if res else []):
        entity = item.get("entity") or {}
        if entity.get("user_id") != user_id:
            # 防御性二次校验：即使上游过滤器异常也绝不泄漏跨租户记录
            continue
        sim = float(item.get("distance", 0.0))
        created_ts = int(entity.get("created_ts") or 0)
        decay = _time_decay_factor(created_ts, now_ts, half_life)
        final_score = 0.75 * sim + 0.25 * decay
        hits.append({
            "id": item["id"],
            "user_id": entity["user_id"],
            "conversation_id": entity.get("conversation_id"),
            "episode_type": entity.get("episode_type", ""),
            "summary": entity.get("summary", ""),
            "created_ts": created_ts,
            "score": round(final_score, 4),
            "similarity": round(sim, 4),
            "source": "milvus",
        })
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:top_k]


async def upsert_episode(
    *,
    episode_id: int,
    user_id: str,
    conversation_id: int,
    episode_type: str,
    summary: str,
    created_ts: int | None = None,
    collection: str | None = None,
) -> None:
    """将单条情节记忆向量化并写入 Milvus（走专用 Milvus 线程池）。"""
    if not user_id or not summary.strip():
        return
    vector = await embeddings.embed_query(summary)
    row = {
        "id": int(episode_id),
        "user_id": user_id,
        "conversation_id": int(conversation_id),
        "episode_type": episode_type,
        "summary": summary[:2048],
        "created_ts": int(created_ts or time.time()),
        "dense": vector,
    }
    col = collection or settings.ltm_milvus_collection
    await milvus_client.acall(_sync_upsert, row, col)


async def search_episodes(
    user_id: str,
    query: str,
    *,
    top_k: int | None = None,
    collection: str | None = None,
) -> list[dict]:
    """按 user_id 强隔离检索用户历史情节记忆（含时间衰减重排）。"""
    if not user_id or not query.strip():
        return []
    k = top_k or settings.ltm_episode_top_k
    vector = await embeddings.embed_query(query)
    col = collection or settings.ltm_milvus_collection
    return await milvus_client.acall(_sync_search, user_id, vector, k, col)
