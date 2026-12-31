"""子 Agent 汇报代码级验真器（借鉴 DeerFlow Report Contract + Acceptance Checks）。

核心不变量：
1. 子 Agent 声明的每一个 verifiable_handle 必须真实存在于代码从工具/库采集的 raw_handles_ledger；
2. 任何 ActionProposal 中携带的 order_id / product_id 也必须在 raw_handles_ledger 中有据可查；
3. 声明 status="ok" 却没有任何 summary_facts 的空汇报视为证据不足；
4. 验真失败时 fail-closed 降级为 insufficient_evidence，绝不放行编造的 ID 或动作提案。
"""
from __future__ import annotations

import re

from app.agents.schemas import ActionProposal, SpecialistReport, VerificationVerdict

_PRODUCT_ID_RE = re.compile(r"(?<![A-Za-z0-9_-])(SKU-[A-Za-z0-9_-]+|P\d{3,}[A-Za-z0-9_-]*)(?![A-Za-z0-9_-])")
_ORDER_ID_RE = re.compile(r"(?:订单(?:号)?\s*[:：#]?\s*([A-Za-z0-9-]{4,32})|(?<![A-Za-z0-9-])(ORD[A-Za-z0-9-]{2,})(?![A-Za-z0-9-]))")
_TRACKING_NO_RE = re.compile(r"(?<![A-Za-z0-9])((?:SF|YT|ZT|JD|EMS)[A-Za-z0-9]{4,})(?![A-Za-z0-9])")
_CITATION_RE = re.compile(r"\[(\d+)\]")


def _extract_text_handles(text: str) -> list[str]:
    found: list[str] = []
    if not text:
        return found
    for m in _PRODUCT_ID_RE.finditer(text):
        found.append(m.group(1))
    for m in _ORDER_ID_RE.finditer(text):
        val = m.group(1) or m.group(2)
        if val:
            found.append(val)
    for m in _TRACKING_NO_RE.finditer(text):
        found.append(m.group(1))
    return list(dict.fromkeys(found))


def verify_synthesized_answer(
    answer: str,
    reports: list[SpecialistReport],
    citations: list[dict],
) -> VerificationVerdict:
    """校验 Synthesizer LLM 自由文本答复中的业务句柄与引用角标，防止汇总阶段幻觉。"""
    allowed_handles: set[str] = set()
    for rep in reports:
        for h in rep.raw_handles_ledger:
            if isinstance(h, str) and h.strip():
                allowed_handles.add(h.strip())
        for fact in rep.summary_facts:
            for h in _extract_text_handles(fact):
                allowed_handles.add(h)

    unverified: list[str] = []
    for h in _extract_text_handles(answer):
        if h not in allowed_handles:
            unverified.append(h)

    valid_cits = {str(c.get("n")) for c in (citations or []) if c.get("n") is not None}
    for m in _CITATION_RE.finditer(answer or ""):
        num = m.group(1)
        if num not in valid_cits:
            unverified.append(f"[{num}]")

    if unverified:
        deduped = list(dict.fromkeys(unverified))
        return VerificationVerdict(
            passed=False,
            unverified_handles=deduped,
            reason=f"synthesized_unverified:{','.join(deduped)}",
        )
    return VerificationVerdict(passed=True, reason="ok")


def _proposal_referenced_ids(proposal: ActionProposal) -> list[str]:
    ids: list[str] = []
    payload = proposal.payload or {}
    sources = [payload]
    if isinstance(payload.get("draft"), dict):
        sources.append(payload["draft"])
    for src in sources:
        for key in ("order_id", "product_id", "sku_id", "tracking_no"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                ids.append(val.strip())
    return ids


def verify_specialist_report(
    report: SpecialistReport,
) -> tuple[SpecialistReport, VerificationVerdict]:
    """校验单份专家汇报，返回（经清洗/降级后的报告, 验收裁决）。"""
    ledger = {h.strip() for h in report.raw_handles_ledger if isinstance(h, str) and h.strip()}
    claimed = [h.strip() for h in report.verifiable_handles if isinstance(h, str) and h.strip()]

    unverified = [h for h in claimed if h not in ledger]

    # 校验动作提案中的业务 ID 是否全部来自权威账本
    valid_proposals: list[ActionProposal] = []
    stripped_count = 0
    for prop in report.action_proposals:
        ref_ids = _proposal_referenced_ids(prop)
        if ref_ids and any(rid not in ledger for rid in ref_ids):
            stripped_count += 1
            continue
        valid_proposals.append(prop)

    # 校验候选商品列表仅保留权威账本中存在的 product_id（供下一轮加购安全续接）
    verified_candidates = [
        c for c in report.presales_candidates
        if isinstance(c, dict) and str(c.get("product_id") or "").strip() in ledger
    ]

    if unverified:
        downgraded = report.model_copy(
            update={
                "status": "insufficient_evidence",
                "verifiable_handles": [h for h in claimed if h in ledger],
                "presales_candidates": verified_candidates,
                "action_proposals": valid_proposals,
                "stop_reason": "unverified_handle",
            }
        )
        return downgraded, VerificationVerdict(
            passed=False,
            unverified_handles=unverified,
            stripped_proposals=stripped_count,
            reason=f"unverified_handles:{','.join(unverified)}",
        )

    if report.status == "ok" and not report.summary_facts:
        downgraded = report.model_copy(
            update={
                "status": "insufficient_evidence",
                "presales_candidates": verified_candidates,
                "action_proposals": valid_proposals,
                "stop_reason": "empty_facts",
            }
        )
        return downgraded, VerificationVerdict(
            passed=False,
            stripped_proposals=stripped_count,
            reason="empty_facts",
        )

    needs_clean = (
        stripped_count > 0
        or len(verified_candidates) != len(report.presales_candidates)
    )
    cleaned = (
        report.model_copy(update={
            "action_proposals": valid_proposals,
            "presales_candidates": verified_candidates,
        })
        if needs_clean
        else report
    )
    return cleaned, VerificationVerdict(
        passed=True,
        stripped_proposals=stripped_count,
        reason="ok" if stripped_count == 0 else "ok_with_stripped_proposals",
    )
