"""网关测试公共夹具:构造包装 MockTransport 的治理 transport,并在每个用例前后清空指标。"""
import httpx
import pytest

from app.gateway.config import GatewayConfig
from app.gateway.circuit import circuits
from app.gateway.metrics import metrics as gateway_metrics
from app.gateway.transport import GovernanceTransport


@pytest.fixture(autouse=True)
def _reset_metrics():
    circuits.reset()
    gateway_metrics.reset()
    yield
    circuits.reset()
    gateway_metrics.reset()


@pytest.fixture()
def make_transport():
    """返回 (工厂):make_transport(handler, purpose='chat', **cfg 覆盖) → (transport, mock)。

    默认把退避时间调到毫秒级,测试不真实等待;需要验证退避时长的用例自行覆盖并
    monkeypatch anyio.sleep。
    """
    def _factory(handler, purpose: str = "chat", **cfg_overrides):
        merged = {
            "backoff_base": 0.001,
            "backoff_max": 0.02,
            "total_timeout": 10.0,
        }
        merged.update(cfg_overrides)              # 显式覆盖优先,避免重复关键字
        cfg = GatewayConfig(**merged)
        mock = httpx.MockTransport(handler)
        return GovernanceTransport(mock, purpose, cfg), mock

    return _factory


def make_request(stream: bool = False) -> httpx.Request:
    return httpx.Request(
        "POST",
        "http://upstream/v1/chat/completions",
        json={"model": "m", "stream": stream},
    )
