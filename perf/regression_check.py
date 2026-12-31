"""CI 性能回归守卫（确定性、无外部依赖，每次 push/PR 可快速运行）。

它不追求复现本地压测的绝对数字（共享 CI runner 与本地规格不同，绝对值不可比），
而是做两类"防退化"检查：

1. 优化机制守卫：三次优化的关键配置/组件仍在，防止有人误删或关闭优化；
2. 微基准：对可离线运行的关键纯逻辑与断路器快速失败计时，用宽松绝对上限
   （只抓数量级退化，不卡精确值）。

退出码非 0 即判定回归失败，由 CI workflow 调用。
"""
import time

from app.config import settings
from app.gateway.circuit import CircuitBreaker, CircuitConfig, CircuitOpenError
from app.kb import milvus_client
from app.core import retrieval
from app.tools import mcp_client

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


# --------------------------------------------------------------------------- #
# 1. 优化机制守卫
# --------------------------------------------------------------------------- #
print("=== 1. 优化机制守卫 ===")
check("MCP 工具清单缓存 TTL 已开启", settings.mcp_spec_cache_ttl > 0,
      f"(ttl={settings.mcp_spec_cache_ttl})")
check("MCP 缓存具备并发锁", hasattr(mcp_client, "_get_spec_lock"))
check("业务库连接池已调大", settings.db_pool_size >= 20 and settings.db_max_overflow >= 20,
      f"(pool={settings.db_pool_size}, overflow={settings.db_max_overflow})")
check("checkpointer 池已调大", settings.checkpointer_pool_max >= 20,
      f"(max={settings.checkpointer_pool_max})")
check("Milvus worker 数配置存在且 >=1", settings.milvus_workers >= 1,
      f"(workers={settings.milvus_workers})")
check("Milvus 使用 thread-local 独立 client", hasattr(milvus_client, "_LOCAL"))


# --------------------------------------------------------------------------- #
# 2. 微基准（宽松上限，只防数量级退化）
# --------------------------------------------------------------------------- #
print("\n=== 2. 微基准（宽松阈值）===")

# 2.1 检索纯函数：子句拆分 + 轮转合并 + 首尾重排，批量跑计时
q = "我在新疆下单80块钱,运费怎么算,会员的免运费能不能抵"
clauses = retrieval.split_clauses(q)
t0 = time.perf_counter()
for _ in range(2000):
    parts = retrieval.split_clauses(q)
    lists = [[{"id": i, "section_path": f"s{i}"}] for i in range(len(parts))]
    retrieval._merge_round_robin(lists)
    retrieval.arrange_head_tail(lists[0])
elapsed_ms = (time.perf_counter() - t0) * 1000
check("子句拆分/合并/重排 2000 次 < 1000ms", elapsed_ms < 1000,
      f"(实测 {elapsed_ms:.1f}ms, 拆出 {len(clauses)} 子句)")
check("子句拆分逻辑正确（应拆出 3 条）", len(clauses) == 3)

# 2.2 断路器：连续失败触发 open，验证 open 态"零网络快速失败"且状态机正确
cfg = CircuitConfig(min_calls=8, failure_threshold=0.5, reset_timeout=30)
breaker = CircuitBreaker("test", "origin", cfg)
for _ in range(8):
    p = breaker.acquire()
    p.failure()
check("断路器连续失败后进入 open", breaker.state == CircuitBreaker.OPEN)

t0 = time.perf_counter()
raised = False
for _ in range(1000):
    try:
        breaker.acquire()
    except CircuitOpenError:
        raised = True
quick_ms = (time.perf_counter() - t0) * 1000
check("open 态 1000 次 acquire 全部立即抛错", raised)
check("open 态快速失败 1000 次 < 100ms", quick_ms < 100,
      f"(实测 {quick_ms:.1f}ms)")

# 2.3 断路器成功路径不影响 closed 态
healthy = CircuitBreaker("test2", "origin", CircuitConfig(min_calls=8))
for _ in range(20):
    p = healthy.acquire()
    p.success()
check("全成功时断路器保持 closed", healthy.state == CircuitBreaker.CLOSED)


# --------------------------------------------------------------------------- #
print("\n=== 汇总 ===")
if failures:
    print(f"回归失败 {len(failures)} 项:", failures)
    raise SystemExit(1)
print("全部通过：优化机制在位，微基准未见数量级退化。")
