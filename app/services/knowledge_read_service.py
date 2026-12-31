"""知识库只读检索服务（由 retrieve_knowledge、query_faq 与多 Agent 知识专家共用）。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from app.config import settings
from app.core import query_understanding, retrieval, selfcheck, trust_boundary
from app.core.confidence import compute_evidence_confidence, snapshot_from_hits

logger = logging.getLogger(__name__)

KnowledgeReadStatus = Literal["strong", "weak", "milvus_unavailable"]


@dataclass(frozen=True)
class KnowledgeReadResult:
    status: KnowledgeReadStatus
    seed_query: str
    evidence_strong: bool
    evidence_confidence: float
    confidence_signals: dict = field(default_factory=dict)
    hits: list[dict] = field(default_factory=list)
    snapshot: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    evidence_text: str = ""
    fallback_source: str = ""
    self_check_reason: str = ""
    retrieval_reason: str = ""
    handles: list[str] = field(default_factory=list)


def citations_from_hits(hits: list[dict], *, retrieval_mod=None) -> list[dict]:
    ret = retrieval_mod or retrieval
    arranged = ret.arrange_head_tail(hits)
    return [
        {
            "n": i + 1,
            "id": h["id"],
            "section_path": h["section_path"],
            "question": h["question"],
            "answer": h["answer"],
            "content_type": h["content_type"],
        }
        for i, h in enumerate(arranged)
    ]


def format_evidence_text(citations: list[dict]) -> str:
    if not settings.trust_boundary_enabled:
        return "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    return "\n".join(
        f"[{c['n']}] {trust_boundary.neutralize_external_text(c['question'])}: "
        f"{trust_boundary.neutralize_external_text(c['answer'])}"
        for c in citations
    )


async def search_verified_knowledge(
    query_raw: str,
    *,
    category: str | None = None,
    pass_rerank_query: bool = True,
    query_understanding_mod=None,
    retrieval_mod=None,
    selfcheck_mod=None,
) -> KnowledgeReadResult:
    """执行标准问改写 → 混合检索（稠密+BM25+重排）→ 置信度闸 → 语义自评闸。"""
    qu = query_understanding_mod or query_understanding
    ret = retrieval_mod or retrieval
    sc = selfcheck_mod or selfcheck

    u = await qu.understand(query_raw)
    query = u["standard"]
    bm25_text = query + (" " + " ".join(u["expanded"]) if u["expanded"] else "")

    try:
        search_kwargs = {
            "strategy": "hybrid_rerank",
            "bm25_text": bm25_text,
        }
        if pass_rerank_query:
            search_kwargs["rerank_query"] = query_raw
        if category:
            search_kwargs["category"] = category
        hits = await ret.search_knowledge(query, **search_kwargs)
        if category and (not hits or hits[0]["rerank_score"] < settings.rerank_min_score):
            search_kwargs["category"] = None
            hits = await ret.search_knowledge(query, **search_kwargs)
    except ret.RetrievalUnavailable as exc:
        return KnowledgeReadResult(
            status="milvus_unavailable",
            seed_query=query,
            evidence_strong=False,
            evidence_confidence=0.0,
            fallback_source="milvus_unavailable",
            retrieval_reason=exc.reason,
        )

    conf = compute_evidence_confidence(hits)
    snapshot = snapshot_from_hits(hits)

    if conf.score < settings.evidence_confidence_threshold:
        return KnowledgeReadResult(
            status="weak",
            seed_query=query,
            evidence_strong=False,
            evidence_confidence=conf.score,
            confidence_signals=conf.signals,
            hits=hits,
            snapshot=snapshot,
            fallback_source="retrieval_low_conf",
        )

    ev_texts = [f"{h['question']} {h['answer']}" for h in hits]
    chk = await sc.check_sufficient(query, ev_texts)
    if not chk["useful"]:
        return KnowledgeReadResult(
            status="weak",
            seed_query=query,
            evidence_strong=False,
            evidence_confidence=conf.score,
            confidence_signals=conf.signals,
            hits=hits,
            snapshot=snapshot,
            fallback_source="self_check",
            self_check_reason=chk["reason"],
        )

    citations = citations_from_hits(hits, retrieval_mod=ret)
    handles = [str(c["id"]) for c in citations if c.get("id") is not None]
    return KnowledgeReadResult(
        status="strong",
        seed_query=query,
        evidence_strong=True,
        evidence_confidence=conf.score,
        confidence_signals=conf.signals,
        hits=hits,
        snapshot=snapshot,
        citations=citations,
        evidence_text=format_evidence_text(citations),
        handles=handles,
    )
