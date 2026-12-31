"""Milvus 多线程安全实验（独立脚本，不改任何线上代码）。

目的：验证「每个线程独占一个独立 pymilvus client」能否规避当年
「多线程共享同一 client 时 gRPC 间歇静默返回空」的正确性问题。

增强版：覆盖真实在线路径用到的 bm25 / dense / hybrid 三种检索，
8 线程、每线程 150 次、重复 2 轮（每组 2400 次），并设共享 client 对照。
判定：相同输入下，任何「空返回」或「结果 id 集合与基准不一致」都记为异常。
"""
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from pymilvus import MilvusClient

from app.config import settings
from app.core import embeddings
from app.gateway import client as gateway
from app.kb import milvus_client

QUERY_TEXT = "运费"
THREADS = 8
PER_THREAD = 150
ROUNDS = 2
COLLECTION = milvus_client.COLLECTION
MODES = ("bm25", "dense", "hybrid")


def _ids(hits):
    return tuple(sorted(h["id"] for h in hits))


def _search(client, mode, vec):
    if mode == "bm25":
        return milvus_client.bm25_search(client, QUERY_TEXT, 10, None, COLLECTION)
    if mode == "dense":
        return milvus_client.dense_search(client, vec, 10, None, COLLECTION)
    return milvus_client.hybrid_search(client, vec, QUERY_TEXT, 10, 50, None, COLLECTION)


def _baseline(vec):
    c = MilvusClient(uri=settings.milvus_uri)
    milvus_client.ensure_collection(c)
    base = {m: _ids(_search(c, m, vec)) for m in MODES}
    total = milvus_client.count(c)
    c.close()
    return base, total


def run_group(shared_client, base_ids, vec):
    barrier = threading.Barrier(THREADS)
    lock = threading.Lock()
    bad_empty, bad_mismatch = [], []
    shared = MilvusClient(uri=settings.milvus_uri) if shared_client else None

    def worker(tid):
        own = shared if shared_client else MilvusClient(uri=settings.milvus_uri)
        if not shared_client:
            milvus_client.ensure_collection(own)
        barrier.wait()
        for i in range(PER_THREAD):
            mode = MODES[i % 3]
            hits = _search(own, mode, vec)
            if len(hits) == 0:
                with lock:
                    bad_empty.append((tid, mode, i))
            elif _ids(hits) != base_ids[mode]:
                with lock:
                    bad_mismatch.append((tid, mode, i))
        if not shared_client:
            own.close()

    for _ in range(ROUNDS):
        with ThreadPoolExecutor(max_workers=THREADS) as ex:
            list(ex.map(worker, range(THREADS)))
    if shared_client:
        shared.close()
    return bad_empty, bad_mismatch


if __name__ == "__main__":
    async def _vec():
        await gateway.startup()
        return await embeddings.embed_query(QUERY_TEXT)

    vec = asyncio.run(_vec())
    base, total = _baseline(vec)
    print(f"集合数据量={total}")
    for m in MODES:
        print(f"  基准[{m}] id 集合={base[m]}")
        assert len(base[m]) > 0, f"基准 {m} 为空，无法判定"

    calls = THREADS * PER_THREAD * ROUNDS
    print(f"\n=== B 组：{THREADS} 线程各独立 client（拟采用）共 {calls} 次 ===")
    b_empty, b_mis = run_group(False, base, vec)
    print(f"空返回={len(b_empty)}  结果不一致={len(b_mis)}")
    if b_empty[:5]: print("  空返回样例:", b_empty[:5])
    if b_mis[:5]: print("  不一致样例:", b_mis[:5])

    print(f"\n=== A 组：{THREADS} 线程共享一个 client（对照）共 {calls} 次 ===")
    a_empty, a_mis = run_group(True, base, vec)
    print(f"空返回={len(a_empty)}  结果不一致={len(a_mis)}")
    if a_empty[:5]: print("  空返回样例:", a_empty[:5])
    if a_mis[:5]: print("  不一致样例:", a_mis[:5])

    print("\n=== 结论 ===")
    print(f"独立 client: 空返回 {len(b_empty)}、不一致 {len(b_mis)}（共 {calls} 次）")
    print(f"共享 client: 空返回 {len(a_empty)}、不一致 {len(a_mis)}（共 {calls} 次）")
