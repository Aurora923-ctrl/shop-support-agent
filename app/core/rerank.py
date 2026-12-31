import re

from app.config import settings
from app.gateway import get_http_client

_VERSION_SEG = re.compile(r"/v\d+$")


def _rerank_url() -> str:
    """把配置里的上游地址拼成 /rerank 端点。每次现算,改配置不用重启。

    地址带不带版本段都收:硅基流动和 Jina 的 rerank 在 /v1 下,Cohere 在 /v2 下,而
    「上游地址」按字面理解很容易只填到域名。少了版本段会打成 https://host/rerank,
    上游回 404,而且只在查询时以 hybrid_rerank 失败的形式冒出来,排障要绕一圈。"""
    base = settings.rerank_base_url.rstrip("/")
    if not _VERSION_SEG.search(base):
        base += "/v1"
    return base + "/rerank"


async def rerank(query: str, docs: list[str], top_n: int | None = None) -> list[tuple[int, float]]:
    """直连上游 /rerank 调 bge-reranker-v2-m3。返回 [(原始索引, 相关分)] 按分降序,截断 top_n。

    rerank 不是 OpenAI 协议里的东西,这个接口走的是 Jina / Cohere 那套形状
    (query + documents,回 results 里的 index 与 relevance_score),所以这里手写请求、
    不用 openai 客户端。重试/超时/打点全部由共享网关 transport 统一处理,本函数只发一次。"""
    if not docs:
        return []
    payload = {"model": settings.rerank_model, "query": query, "documents": docs,
               "top_n": top_n or len(docs)}
    client = get_http_client("rerank")
    resp = await client.post(
        _rerank_url(), json=payload,
        headers={"Authorization": f"Bearer {settings.rerank_api_key}"},
    )
    resp.raise_for_status()
    results = resp.json()["results"]
    ranked = sorted(((r["index"], float(r["relevance_score"])) for r in results),
                    key=lambda x: x[1], reverse=True)
    return ranked[:top_n] if top_n else ranked
