"""上游调用层指标:次数/延迟样本/状态码/错误类型。内存计数 + 日志,可对接 Langfuse。

这是现有 49 个业务/评估指标之外的新维度(HTTP 上游层),不重复。P50/P95 靠保留
最近 N 个延迟样本排序取分位,不引入 numpy。
"""
import threading
from collections import defaultdict, deque


class Metrics:
    def __init__(self, window: int = 2048):
        self._lock = threading.Lock()
        self.counts = defaultdict(int)                  # 请求/成功/失败/重试次数
        self.status = defaultdict(int)                  # 状态码分布
        self.errors = defaultdict(int)                  # 错误类型分布
        self.latency_ms: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))

    def record(self, purpose: str, ok: bool, ms: int,
               status_code: int | None, err: str | None, retries: int) -> None:
        with self._lock:
            self.counts[f"{purpose}.total"] += 1
            self.counts[f"{purpose}.{'ok' if ok else 'fail'}"] += 1
            self.counts[f"{purpose}.retries"] += retries
            if status_code:
                self.status[f"{purpose}.{status_code}"] += 1
            if err:
                self.errors[f"{purpose}.{err}"] += 1
            self.latency_ms[purpose].append(ms)

    def increment(self, key: str, amount: int = 1) -> None:
        with self._lock:
            self.counts[key] += amount

    def percentile(self, purpose: str, p: float) -> float:
        vals = sorted(self.latency_ms.get(purpose, []))
        if not vals:
            return 0.0
        return float(vals[min(len(vals) - 1, int(len(vals) * p))])

    def snapshot(self) -> dict:
        """供 /observability 与日志读取;后续可在此对接 Langfuse。"""
        with self._lock:
            return {
                "counts": dict(self.counts),
                "status": dict(self.status),
                "errors": dict(self.errors),
                "p50": {k: self.percentile(k, 0.50) for k in self.latency_ms},
                "p95": {k: self.percentile(k, 0.95) for k in self.latency_ms},
            }

    def reset(self) -> None:
        """测试用:清空全部计数与样本。"""
        with self._lock:
            self.counts.clear()
            self.status.clear()
            self.errors.clear()
            self.latency_ms.clear()


metrics = Metrics()
