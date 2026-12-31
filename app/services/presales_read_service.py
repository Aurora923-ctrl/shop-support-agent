"""售前导购只读查询服务（复用于多 Agent 导购专家，不触发加购写入与 interrupt）。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import HumanMessage

from app.config import settings
from app.core import retrieval
from app.graph import presales_flow

logger = logging.getLogger(__name__)

PresalesReadStatus = Literal["ok", "empty", "aggregate", "needs_clarification", "failed"]


@dataclass(frozen=True)
class PresalesReadResult:
    status: PresalesReadStatus
    candidates: list[dict] = field(default_factory=list)
    rank_scores: list[dict] = field(default_factory=list)
    aggregate: dict = field(default_factory=dict)
    kb_citations: list[dict] = field(default_factory=list)
    clarification: str = ""
    error_code: str = ""
    comparison_table: str = ""
    handles: list[str] = field(default_factory=list)


async def search_presales_readonly(
    query: str,
    *,
    conversation_id: int = 0,
    user_id: str = "",
    product_ids: list[str] | None = None,
    user_memory_profile: str = "",
    entities: dict | None = None,
    enrich_kb: bool = True,
) -> PresalesReadResult:
    """无状态执行售前只读 Text-to-SQL / 固定商品回查 + 确定性重排 + 可选知识补齐。"""
    merged_entities = dict(entities or {})
    if product_ids:
        merged_entities["product_ids"] = list(product_ids)

    ephemeral_state: dict = {
        "messages": [HumanMessage(content=query)],
        "resolved_query": query,
        "conversation_id": conversation_id,
        "user_id": user_id,
        "entities": merged_entities,
        "user_memory_profile": user_memory_profile,
        "presales_query_context": [],
        "presales_clarify_count": 0,
    }

    prep = await presales_flow.prepare_presales_query(ephemeral_state)
    ephemeral_state.update(prep)
    if prep.get("presales_flow_status") == "query_invalid":
        return PresalesReadResult(status="failed", error_code="query_invalid")
    if prep.get("presales_parse_status") == "needs_clarification":
        return PresalesReadResult(
            status="needs_clarification",
            clarification=str(prep.get("presales_sql_clarification") or presales_flow.CLARIFY_REPLY_TEXT),
        )

    search_out = await presales_flow.search_candidates(ephemeral_state)
    ephemeral_state.update(search_out)

    flow_status = search_out.get("presales_flow_status")
    if flow_status in {"query_invalid", "search_failed"}:
        return PresalesReadResult(
            status="failed",
            error_code=str(search_out.get("presales_sql_error_code") or flow_status or "search_failed"),
        )
    if search_out.get("presales_parse_status") == "needs_clarification":
        return PresalesReadResult(
            status="needs_clarification",
            clarification=str(search_out.get("presales_sql_clarification") or presales_flow.CLARIFY_REPLY_TEXT),
        )
    if search_out.get("presales_sql_result_kind") == "aggregate":
        agg = dict(search_out.get("presales_sql_aggregate") or {})
        return PresalesReadResult(status="aggregate", aggregate=agg)

    candidates = list(search_out.get("presales_candidates") or [])
    if not candidates:
        return PresalesReadResult(status="empty")

    ranked, scores = presales_flow.rank_candidates(ephemeral_state, candidates)
    comparison = presales_flow.render_comparison(ranked)

    kb_citations: list[dict] = []
    if enrich_kb and settings.presales_kb_enrichment_enabled and ranked:
        try:
            kb_evidence = await retrieval.search_product_knowledge(query, ranked)
            kb_citations = list(kb_evidence.get("citations") or [])
        except Exception as exc:
            logger.warning("售前只读服务知识补齐降级：%s", type(exc).__name__)

    handles: list[str] = []
    for c in ranked:
        pid = str(c.get("product_id") or "").strip()
        if pid and pid not in handles:
            handles.append(pid)
    for cit in kb_citations:
        cid = str(cit.get("id") or "").strip()
        if cid and cid not in handles:
            handles.append(cid)

    return PresalesReadResult(
        status="ok",
        candidates=ranked,
        rank_scores=scores,
        kb_citations=kb_citations,
        comparison_table=comparison,
        handles=handles,
    )
