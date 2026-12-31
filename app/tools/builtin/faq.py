"""内置 FAQ 知识检索工具：复用 knowledge_read_service 单一检索与置信度闸管线。"""
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.core import query_understanding, retrieval, selfcheck
from app.services import knowledge_read_service
from app.tools import registry


class FaqInput(BaseModel):
    keyword: str = Field(description="用户咨询的政策/规则/操作类问题(可用原话)")
    category: str | None = Field(default=None, description="可选:按品类过滤,如『运费』『退货』『商品手册』")


@tool(args_schema=FaqInput)
async def query_faq(keyword: str, category: str | None = None) -> dict:
    """查询常见问题/政策知识库(混合检索+重排)。用于政策、规则、时效、费用、商品手册等通用问题。
    返回带编号证据供作答引用;证据不足时返回 sufficient=False,请据此向用户拒答。"""
    res = await knowledge_read_service.search_verified_knowledge(
        keyword,
        category=category,
        pass_rerank_query=False,
        query_understanding_mod=query_understanding,
        retrieval_mod=retrieval,
        selfcheck_mod=selfcheck,
    )
    if res.status == "milvus_unavailable":
        return {
            "sufficient": False,
            "source": "milvus_unavailable",
            "reason": f"知识库暂时不可用({res.retrieval_reason})，请转人工客服",
            "evidence_confidence": 0.0,
            "confidence_signals": {},
            "retrieved_snapshot": [],
            "citations": [],
        }
    if not res.evidence_strong:
        reason = (
            res.self_check_reason
            if res.fallback_source == "self_check"
            else f"检索证据不足(confidence={res.evidence_confidence:.3f})"
        )
        return {
            "sufficient": False,
            "source": res.fallback_source or "retrieval_low_conf",
            "reason": reason,
            "evidence_confidence": res.evidence_confidence,
            "confidence_signals": res.confidence_signals,
            "retrieved_snapshot": res.snapshot,
            "citations": [],
        }
    return {
        "sufficient": True,
        "evidence": res.evidence_text,
        "citations": res.citations,
        "evidence_confidence": res.evidence_confidence,
        "confidence_signals": res.confidence_signals,
    }


# query_faq 走 RAG 管线(改写+混合检索+重排+自评,多次上游往返):远慢于默认 5s 给 30s;
# 超时多为上游慢而非瞬时抖动,重试大概率仍超时纯烧时间 → max_retries=0
registry.register(registry.spec_from_langchain_tool(
    query_faq, source="builtin", timeout=30.0, max_retries=0))
