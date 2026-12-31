"""多 Agent 汇总节点（Fan-in）：二次验真 + 融合流式答复 + 聚合动作提案。"""
from __future__ import annotations

import json
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.schemas import DOMAIN_LABELS, SpecialistReport
from app.agents.verifier import verify_specialist_report, verify_synthesized_answer
from app.core.llm import get_chat_model
from app.core.prompts import MULTI_AGENT_SYNTHESIZE_SYSTEM

logger = logging.getLogger(__name__)


def _user_text(state: dict) -> str:
    for m in reversed(state.get("messages") or []):
        if isinstance(m, HumanMessage):
            return m.content or ""
    return str(state.get("resolved_query") or "")


def _merge_citations(reports: list[SpecialistReport]) -> list[dict]:
    merged: list[dict] = []
    seen_ids: set[str] = set()
    for rep in reports:
        for cit in rep.citations:
            cid = str(cit.get("id") or "")
            if cid and cid in seen_ids:
                continue
            if cid:
                seen_ids.add(cid)
            merged.append({**cit, "n": len(merged) + 1})
    return merged


def _merge_actions(reports: list[SpecialistReport]) -> list[dict]:
    """将专家提案转换为前端 renderActions 原生识别的顶层契约格式。"""
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    needs_handoff = False
    for rep in reports:
        if rep.status in {"timeout", "error", "insufficient_evidence"}:
            needs_handoff = True
        for prop in rep.action_proposals:
            payload = dict(prop.payload or {})
            key = (prop.type, json.dumps(payload, sort_keys=True, ensure_ascii=False))
            if key in seen:
                continue
            seen.add(key)
            item: dict = {"type": prop.type}
            if prop.type == "select_order":
                item["orders"] = payload.get("orders") or []
            elif prop.type in {"create_ticket", "quality_refund_form"}:
                item["draft"] = payload.get("draft") or {}
            elif prop.type == "transfer_human" and payload.get("reason_code"):
                item["reason_code"] = payload["reason_code"]
            out.append(item)
    if needs_handoff and not any(a["type"] == "transfer_human" for a in out):
        out.append({"type": "transfer_human", "reason_code": "multi_agent_degraded"})
    return out


def _deterministic_fallback_answer(reports: list[SpecialistReport]) -> str:
    lines: list[str] = []
    for idx, rep in enumerate(reports, 1):
        title = DOMAIN_LABELS.get(rep.domain, rep.domain)
        body = " ".join(rep.summary_facts) if rep.summary_facts else "暂未查到确切信息。"
        lines.append(f"{idx}. **{title}**：{body}")
    return "\n".join(lines) if lines else "抱歉，暂时未能查到相关信息，建议您转接人工客服处理。"


async def synthesize_node(state: dict) -> dict:
    """消费全部并发专家的 SpecialistReport，二次验真后流式生成统一客服答复。"""
    raw_reports = state.get("specialist_reports") or []
    verified_reports: list[SpecialistReport] = []
    verdict_trace: list[dict] = []

    for raw in raw_reports:
        rep = raw if isinstance(raw, SpecialistReport) else SpecialistReport.model_validate(raw)
        checked, verdict = verify_specialist_report(rep)
        verified_reports.append(checked)
        verdict_trace.append({
            "task_id": checked.task_id,
            "domain": checked.domain,
            "status": checked.status,
            "elapsed_ms": checked.elapsed_ms,
            "verified": verdict.passed,
            "stop_reason": checked.stop_reason,
        })

    citations = _merge_citations(verified_reports)
    actions = _merge_actions(verified_reports)

    payload_blocks = []
    for rep in verified_reports:
        payload_blocks.append({
            "domain": DOMAIN_LABELS.get(rep.domain, rep.domain),
            "status": rep.status,
            "facts": rep.summary_facts,
            "stop_reason": rep.stop_reason,
        })

    profile = str(state.get("user_memory_profile") or "").strip()
    human_parts = [f"用户原话：{_user_text(state)}"]
    if profile:
        human_parts.append(f"客户长期偏好（仅供参考，与本轮冲突时以本轮为准）：\n{profile}")
    human_parts.append(
        "各领域只读专家核查结果（仅可依据下列已核实事实作答，严禁编造）：\n"
        + json.dumps(payload_blocks, ensure_ascii=False, indent=2)
    )
    if citations:
        cit_text = "\n".join(
            f"[{c['n']}] {c.get('section_path', '')} | {c.get('question', '')}: {c.get('answer', '')}"
            for c in citations
        )
        human_parts.append(f"可引用知识编号：\n{cit_text}")

    try:
        model = get_chat_model()
        resp = await model.ainvoke([
            SystemMessage(content=MULTI_AGENT_SYNTHESIZE_SYSTEM),
            HumanMessage(content="\n\n".join(human_parts)),
        ])
        answer = resp.content if isinstance(resp.content, str) and resp.content.strip() else ""
    except Exception:  # noqa: BLE001
        logger.warning("多 Agent 汇总模型调用失败，降级为确定性拼接", exc_info=True)
        answer = ""

    synthesis_verified = True
    synthesis_verify_reason = "ok"
    if answer:
        synth_verdict = verify_synthesized_answer(answer, verified_reports, citations)
        if not synth_verdict.passed:
            logger.warning(
                "多 Agent 汇总输出验真拦截，降级为确定性拼接 reason=%s",
                synth_verdict.reason,
            )
            synthesis_verified = False
            synthesis_verify_reason = synth_verdict.reason
            answer = ""

    if not answer:
        answer = _deterministic_fallback_answer(verified_reports)

    # 若售前专家查到并验真了商品候选，回填到 presales_candidates，保证用户点「加入购物车」可无缝续接。
    presales_candidates: list[dict] = []
    for rep in verified_reports:
        if rep.domain == "presales" and rep.presales_candidates:
            presales_candidates = list(rep.presales_candidates)
            break

    out: dict = {
        "messages": [AIMessage(content=answer)],
        "citations": citations,
        "suggested_actions": actions,
        "trace": {
            "multi_agent_synthesis": {
                "report_count": len(verified_reports),
                "reports": verdict_trace,
                "action_count": len(actions),
                "synthesis_verified": synthesis_verified,
                "synthesis_verify_reason": synthesis_verify_reason,
            }
        },
    }
    if presales_candidates:
        out["presales_candidates"] = presales_candidates
    return out
