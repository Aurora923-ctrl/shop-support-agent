"""网关治理参数:按用途(chat/embed/rerank)各给一组默认值,后续可由 settings 覆盖。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class GatewayConfig:
    total_timeout: float = 20.0          # 整轮 deadline(含全部重试),客服场景建议 10~20s
    connect_timeout: float = 5.0         # 单次建连超时
    read_timeout: float = 15.0           # 单次读超时
    max_retries: int = 3                 # 最大重试次数(不含首次)
    backoff_base: float = 0.5            # 退避基数(秒)
    backoff_max: float = 20.0            # 退避封顶
    respect_retry_after: bool = True     # 429 是否优先采用 Retry-After
    retryable_status: tuple[int, ...] = (429, 500, 502, 503, 504)


_PROFILES: dict[str, GatewayConfig] = {
    "chat": GatewayConfig(),
    "embed": GatewayConfig(total_timeout=30.0, read_timeout=20.0),
    # Preserve rerank's pre-gateway 60s request budget while bounding all retries together.
    "rerank": GatewayConfig(total_timeout=60.0, read_timeout=60.0),
    "vision": GatewayConfig(
        total_timeout=60.0, connect_timeout=5.0, read_timeout=50.0, max_retries=0,
    ),
}


def profile_for(purpose: str) -> GatewayConfig:
    """未知用途回落默认 profile。"""
    return _PROFILES.get(purpose, GatewayConfig())
