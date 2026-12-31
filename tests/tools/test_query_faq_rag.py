import pytest

from app.config import settings
from app.tools.builtin import faq


@pytest.mark.asyncio
async def test_query_faq_sufficient(monkeypatch):
    async def fake_understand(q): return {"standard": q, "expanded": ["运费"]}
    monkeypatch.setattr("app.core.query_understanding.understand", fake_understand)
    async def fake_search(query, strategy="hybrid_rerank", top_k=None, category=None,
                          client=None, collection="knowledge", bm25_text=None):
        return [
            {"id": 1, "rerank_score": 0.9, "question": "运费", "answer": "满99包邮",
             "section_path": "运费政策", "content_type": "faq", "category": "运费"},
            {"id": 2, "rerank_score": 0.6, "question": "退货", "answer": "七天无理由",
             "section_path": "退货政策", "content_type": "policy", "category": "退货"},
        ]
    monkeypatch.setattr("app.core.retrieval.search_knowledge", fake_search)
    async def fake_check(q, texts): return {"useful": True, "reason": "够"}
    monkeypatch.setattr("app.core.selfcheck.check_sufficient", fake_check)

    out = await faq.query_faq.ainvoke({"keyword": "邮费多少"})
    assert out["sufficient"] is True
    assert out["citations"][0]["n"] == 1 and out["citations"][0]["section_path"]
    assert "[1]" in out["evidence"]


@pytest.mark.asyncio
async def test_query_faq_retrieval_low_conf(monkeypatch):
    async def fake_understand(q): return {"standard": q, "expanded": []}
    monkeypatch.setattr("app.core.query_understanding.understand", fake_understand)
    async def fake_search(*args, **kwargs):
        # A usable-looking Top1 must still fail when the legacy composite gate is high.
        return [{"id": 1, "rerank_score": 0.8, "question": "其他内容",
                 "answer": "无关证据", "section_path": "其他",
                 "content_type": "faq", "category": "其他"}]
    monkeypatch.setattr("app.core.retrieval.search_knowledge", fake_search)
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.9)
    async def unexpected_self_check(*args, **kwargs):
        pytest.fail("low confidence should be rejected before semantic self-check")
    monkeypatch.setattr("app.core.selfcheck.check_sufficient", unexpected_self_check)
    out = await faq.query_faq.ainvoke({"keyword": "火星车怎么买"})
    assert out["sufficient"] is False and out["source"] == "retrieval_low_conf"
    assert out["evidence_confidence"] < 0.9
    assert "confidence_signals" in out


@pytest.mark.asyncio
async def test_query_faq_uses_legacy_confidence_threshold_not_rerank_min(monkeypatch):
    async def fake_understand(q): return {"standard": q, "expanded": []}
    monkeypatch.setattr("app.core.query_understanding.understand", fake_understand)
    async def fake_search(*args, **kwargs):
        return [
            {"id": 1, "rerank_score": 0.9, "question": "运费政策",
             "answer": "满99元包邮，偏远地区运费另计",
             "section_path": "运费政策", "content_type": "faq", "category": "运费"},
            {"id": 2, "rerank_score": 0.6, "question": "退货运费",
             "answer": "退货运费由买家承担",
             "section_path": "退货政策", "content_type": "policy", "category": "退货"},
        ]
    monkeypatch.setattr("app.core.retrieval.search_knowledge", fake_search)
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.26)
    async def fake_check(q, texts): return {"useful": True, "reason": "够"}
    monkeypatch.setattr("app.core.selfcheck.check_sufficient", fake_check)

    out = await faq.query_faq.ainvoke({"keyword": "运费政策"})
    assert out["sufficient"] is True
    assert out["evidence_confidence"] >= 0.26
    assert out["confidence_signals"]["key_clause_hit"] is True


@pytest.mark.asyncio
async def test_query_faq_category_fallback(monkeypatch):
    # 模型猜错 category(与入库值不符)→ 过滤后空;应回退到不过滤重试并命中
    async def fake_understand(q): return {"standard": q, "expanded": []}
    monkeypatch.setattr("app.core.query_understanding.understand", fake_understand)

    async def fake_search(query, strategy="hybrid_rerank", top_k=None,
                          category=None, client=None, collection="knowledge", bm25_text=None):
        if category:  # 猜错的品类 → 精确过滤命中空
            return []
        return [{"id": 1, "rerank_score": 0.9, "question": "运费", "answer": "满99包邮",
                 "section_path": "运费政策", "content_type": "faq", "category": "运费"}]
    monkeypatch.setattr("app.core.retrieval.search_knowledge", fake_search)
    async def fake_check(q, texts): return {"useful": True, "reason": "够"}
    monkeypatch.setattr("app.core.selfcheck.check_sufficient", fake_check)

    out = await faq.query_faq.ainvoke({"keyword": "邮费", "category": "不存在的品类"})
    assert out["sufficient"] is True and out["citations"][0]["id"] == 1


@pytest.mark.asyncio
async def test_query_faq_self_check_fail(monkeypatch):
    async def fake_understand(q): return {"standard": q, "expanded": []}
    monkeypatch.setattr("app.core.query_understanding.understand", fake_understand)
    async def fake_search(query, **kw):
        return [{"id": 1, "rerank_score": 0.8, "question": "运费", "answer": "满99包邮",
                 "section_path": "p", "content_type": "faq", "category": "运费"}]
    monkeypatch.setattr("app.core.retrieval.search_knowledge", fake_search)
    async def fake_check(q, texts): return {"useful": False, "reason": "问型号但证据只讲运费"}
    monkeypatch.setattr("app.core.selfcheck.check_sufficient", fake_check)
    out = await faq.query_faq.ainvoke({"keyword": "Pro型号能自动铲屎吗"})
    assert out["sufficient"] is False and out["source"] == "self_check"
    assert "型号" in out["reason"]


@pytest.mark.asyncio
async def test_query_faq_milvus_failure_returns_safe_result(monkeypatch):
    async def fake_understand(q): return {"standard": q, "expanded": []}
    monkeypatch.setattr("app.core.query_understanding.understand", fake_understand)

    async def fail_search(*args, **kwargs):
        raise faq.retrieval.RetrievalUnavailable("timeout")

    monkeypatch.setattr("app.core.retrieval.search_knowledge", fail_search)
    out = await faq.query_faq.ainvoke({"keyword": "退货政策"})
    assert out["sufficient"] is False
    assert out["source"] == "milvus_unavailable"
    assert out["evidence_confidence"] == 0.0
    assert out["retrieved_snapshot"] == []
