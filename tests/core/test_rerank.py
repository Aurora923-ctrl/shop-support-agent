import pytest

from app.config import settings
from app.core import rerank as rr


@pytest.mark.parametrize("base, want", [
    # 默认那份:带 /v1,直接接 /rerank
    ("https://api.siliconflow.cn/v1", "https://api.siliconflow.cn/v1/rerank"),
    ("https://api.siliconflow.cn/v1/", "https://api.siliconflow.cn/v1/rerank"),
    # 「上游地址」按字面填、没带版本段:补一个 /v1,否则打到 /rerank 直接 404,
    # 而且只会在查询时以 hybrid_rerank 失败的形式冒出来,排障要绕一圈
    ("https://api.siliconflow.cn", "https://api.siliconflow.cn/v1/rerank"),
    ("https://api.siliconflow.cn/", "https://api.siliconflow.cn/v1/rerank"),
    # 已经带了版本段的别乱动:Cohere 的 rerank 在 /v2 下
    ("https://api.cohere.com/v2", "https://api.cohere.com/v2/rerank"),
])
def test_rerank_url_容忍带不带版本段(monkeypatch, base, want):
    monkeypatch.setattr(settings, "rerank_base_url", base)
    assert rr._rerank_url() == want


def test_rerank_url_每次现算_不在导入时冻住(monkeypatch):
    # 冻在模块级的话,改了配置要重启进程才生效,测试里也没法换上游
    monkeypatch.setattr(settings, "rerank_base_url", "https://a.example.com/v1")
    first = rr._rerank_url()
    monkeypatch.setattr(settings, "rerank_base_url", "https://b.example.com/v1")
    assert first != rr._rerank_url() == "https://b.example.com/v1/rerank"


@pytest.mark.asyncio
async def test_rerank_orders_and_truncates(monkeypatch):
    """rerank 现在只负责发一次请求 + 解析排序;重试/超时由网关 transport 负责。"""

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": [
                {"index": 0, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.9},
                {"index": 2, "relevance_score": 0.5},
            ]}

    class _Client:
        async def post(self, url, json, headers):
            return _Resp()

    monkeypatch.setattr("app.core.rerank.get_http_client", lambda purpose: _Client())
    out = await rr.rerank("q", ["a", "b", "c"], top_n=2)
    assert out == [(1, 0.9), (2, 0.5)]


@pytest.mark.asyncio
async def test_rerank_empty_docs():
    # 空文档直接返回,不发请求
    assert await rr.rerank("q", []) == []
