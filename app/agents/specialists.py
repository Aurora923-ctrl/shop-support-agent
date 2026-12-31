"""只读领域专家执行器（经 LangGraph Send 并行运行）。

每个专家严格只读，复用 app/services/*_read_service.py 作为单一事实来源：
- 带单专家硬超时（settings.multi_agent_specialist_timeout_seconds），超时返回 partial/timeout 报告；
- 通过 LangGraph get_stream_writer() 实时推送 subagent_status 自定义进度事件；
- 返回前必经 verifier.verify_specialist_report() 代码级验真。
"""
from __future__ import annotations

import asyncio
import logging
import time

from langgraph.config import get_stream_writer

from app.agents.schemas import (
    ActionProposal,
    DOMAIN_LABELS,
    SpecialistReport,
    SubTask,
)
from app.agents.verifier import verify_specialist_report
from app.config import settings
from app.graph import direct_query
from app.services import (
    diagnosis_read_service,
    knowledge_read_service,
    order_read_service,
    presales_read_service,
)

logger = logging.getLogger(__name__)


def _emit_status(payload: dict) -> None:
    """安全发送自定义流事件；非流式或单测环境下静默跳过。"""
    try:
        writer = get_stream_writer()
        if writer is not None:
            writer({"type": "subagent_status", **payload})
    except Exception:  # noqa: BLE001
        pass


async def _run_order_logistics(
    task: SubTask, *, user_id: str, conversation_id: int,
) -> SpecialistReport:
    order_id = str((task.entities or {}).get("order_id") or "").strip()
    if not order_id:
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="insufficient_evidence",
            summary_facts=["未提供明确订单号，无法直接查询订单或物流状态。"],
            stop_reason="missing_order_id",
        )
    include_logistics = any(
        kw in task.sub_query for kw in ("物流", "快递", "到哪", "发货", "配送", "轨迹", "签收")
    )
    res = await order_read_service.fetch_order_and_logistics(
        user_id,
        order_id,
        conversation_id,
        include_logistics=include_logistics,
        call_id_prefix=f"ma-{task.task_id}",
    )
    if res.status == "ok":
        facts: list[str] = []
        if res.order:
            facts.append(direct_query.render_order_answer(res.order))
        if res.logistics:
            facts.append(direct_query.render_logistics_answer(res.logistics))
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="ok",
            summary_facts=facts,
            verifiable_handles=list(res.handles),
            raw_handles_ledger=list(res.handles),
        )
    if res.status == "order_not_owned":
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="insufficient_evidence",
            summary_facts=[f"未在您的本人订单中找到订单 {order_id}，请核对订单号。"],
            stop_reason="order_not_owned",
        )
    if res.status == "missing_tracking_no" and res.order:
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="partial",
            summary_facts=[
                direct_query.render_order_answer(res.order),
                "该订单暂未生成物流单号。",
            ],
            verifiable_handles=list(res.handles),
            raw_handles_ledger=list(res.handles),
            stop_reason="missing_tracking_no",
        )
    return SpecialistReport(
        task_id=task.task_id,
        domain=task.domain,
        status="error",
        summary_facts=["订单或物流查询接口暂时不可用。"],
        verifiable_handles=list(res.handles),
        raw_handles_ledger=list(res.handles),
        action_proposals=[ActionProposal(type="transfer_human", label="转人工核查订单")],
        stop_reason=res.status,
    )


async def _run_aftersales_diagnosis(
    task: SubTask, *, user_id: str, conversation_id: int,
) -> SpecialistReport:
    res = await diagnosis_read_service.run_readonly_diagnosis(
        user_id,
        task.sub_query,
        conversation_id=conversation_id,
        entities=task.entities,
    )
    if res.status == "ok":
        facts = [res.facts_summary] if res.facts_summary else []
        if res.steps:
            step_titles = "；".join(s.get("title", "") for s in res.steps if s.get("title"))
            if step_titles:
                facts.append(f"建议优先排障步骤：{step_titles}")
        if res.reply_text:
            facts.append(res.reply_text)
        proposals: list[ActionProposal] = []
        if res.proposed_action == "quality_refund_form":
            if res.refund_owned and res.refund_draft:
                proposals.append(ActionProposal(
                    type="quality_refund_form",
                    label="申请这件商品退款",
                    payload={"draft": res.refund_draft},
                ))
            else:
                proposals.append(ActionProposal(type="transfer_human", label="转人工处理售后"))
        elif res.proposed_action == "create_ticket":
            proposals.append(ActionProposal(
                type="create_ticket",
                label="建工单",
                payload={"draft": res.ticket_draft or {"ticket_type": "售后", "description": res.facts_summary}},
            ))
        elif res.proposed_action == "transfer_human":
            proposals.append(ActionProposal(type="transfer_human", label="转人工处理售后"))
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="ok",
            summary_facts=facts,
            verifiable_handles=list(res.handles),
            raw_handles_ledger=list(res.handles),
            action_proposals=proposals,
        )
    if res.status == "needs_order_selection":
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="partial",
            summary_facts=["您名下存在多笔订单，需要您明确指定具体订单号后才能进一步核验保修/退换资格。"],
            verifiable_handles=list(res.handles),
            raw_handles_ledger=list(res.handles),
            action_proposals=[ActionProposal(
                type="select_order",
                label="选择要核查的订单",
                payload={"orders": res.order_options},
            )],
            stop_reason="needs_order_selection",
        )
    if res.status == "no_order":
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="insufficient_evidence",
            summary_facts=["未查到可诊断的本人订单记录。"],
            stop_reason="no_order",
        )
    return SpecialistReport(
        task_id=task.task_id,
        domain=task.domain,
        status="error",
        summary_facts=["售后诊断服务暂时不可用。"],
        action_proposals=[ActionProposal(type="transfer_human", label="转人工处理售后")],
        stop_reason=res.status,
    )


async def _run_presales(
    task: SubTask, *, user_id: str, conversation_id: int, user_memory_profile: str,
) -> SpecialistReport:
    product_ids = (task.entities or {}).get("product_ids")
    res = await presales_read_service.search_presales_readonly(
        task.sub_query,
        conversation_id=conversation_id,
        user_id=user_id,
        product_ids=product_ids if isinstance(product_ids, list) else None,
        user_memory_profile=user_memory_profile,
        entities=task.entities,
        enrich_kb=True,
    )
    if res.status == "ok":
        facts: list[str] = []
        for c in res.candidates[:3]:
            pid = str(c.get("product_id") or "")
            name = str(c.get("product_name") or "")
            price = c.get("price")
            warranty = c.get("warranty_months")
            spec = c.get("spec") or ""
            facts.append(
                f"商品 {pid}「{name}」({spec})：价格 ¥{price}，保修 {warranty} 个月，库存 {c.get('stock')}"
            )
        proposals = (
            [ActionProposal(type="add_to_cart", label="加入购物车")]
            if res.candidates else []
        )
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="ok",
            summary_facts=facts,
            verifiable_handles=list(res.handles),
            raw_handles_ledger=list(res.handles),
            citations=list(res.kb_citations),
            presales_candidates=list(res.candidates[:5]),
            action_proposals=proposals,
        )
    if res.status == "aggregate":
        agg = res.aggregate
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="ok",
            summary_facts=[f"符合条件的在售商品共 {agg.get('count', 0)} 款，统计结果：{agg.get('fn')}({agg.get('field')})={agg.get('value')}"],
        )
    if res.status == "needs_clarification":
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="partial",
            summary_facts=[res.clarification or "需要您补充预算或规格偏好以便精准筛选商品。"],
            stop_reason="needs_clarification",
        )
    if res.status == "empty":
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="insufficient_evidence",
            summary_facts=["当前在售商品中未找到完全符合该条件的候选商品。"],
            stop_reason="empty_candidates",
        )
    return SpecialistReport(
        task_id=task.task_id,
        domain=task.domain,
        status="error",
        summary_facts=["商品筛选服务暂时不可用。"],
        stop_reason=res.error_code or "presales_failed",
    )


async def _run_knowledge(task: SubTask) -> SpecialistReport:
    res = await knowledge_read_service.search_verified_knowledge(task.sub_query)
    if res.status == "strong":
        facts = [
            f"{c['section_path']} | {c['question']}：{c['answer']}"
            for c in res.citations[:4]
        ]
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="ok",
            summary_facts=facts,
            verifiable_handles=list(res.handles),
            raw_handles_ledger=list(res.handles),
            citations=list(res.citations),
        )
    if res.status == "milvus_unavailable":
        return SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="error",
            summary_facts=["知识库检索服务暂时不可用。"],
            action_proposals=[ActionProposal(type="transfer_human", label="转人工咨询政策")],
            stop_reason="milvus_unavailable",
        )
    return SpecialistReport(
        task_id=task.task_id,
        domain=task.domain,
        status="insufficient_evidence",
        summary_facts=["知识库中未检索到足够确切的政策依据，不敢盲目作答。"],
        action_proposals=[ActionProposal(type="transfer_human", label="转人工确认规则")],
        stop_reason=res.fallback_source or "weak_evidence",
    )


async def execute_specialist(
    task: SubTask,
    *,
    user_id: str = "",
    conversation_id: int = 0,
    user_memory_profile: str = "",
    timeout_seconds: float | None = None,
) -> SpecialistReport:
    """执行单个只读专家，带超时熔断、流式状态推送与代码级验真。"""
    timeout = (
        settings.multi_agent_specialist_timeout_seconds
        if timeout_seconds is None
        else timeout_seconds
    )
    label = DOMAIN_LABELS.get(task.domain, task.domain)
    started = time.monotonic()
    _emit_status({
        "task_id": task.task_id,
        "domain": task.domain,
        "label": label,
        "status": "started",
    })

    async def _dispatch() -> SpecialistReport:
        if task.domain == "order_logistics":
            return await _run_order_logistics(
                task, user_id=user_id, conversation_id=conversation_id,
            )
        if task.domain == "aftersales_diagnosis":
            return await _run_aftersales_diagnosis(
                task, user_id=user_id, conversation_id=conversation_id,
            )
        if task.domain == "presales":
            return await _run_presales(
                task,
                user_id=user_id,
                conversation_id=conversation_id,
                user_memory_profile=user_memory_profile,
            )
        return await _run_knowledge(task)

    try:
        report = await asyncio.wait_for(_dispatch(), timeout=timeout)
    except asyncio.TimeoutError:
        report = SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="timeout",
            summary_facts=[f"{label}响应超时，暂未获取到该部分结果。"],
            action_proposals=[ActionProposal(type="transfer_human", label="转人工跟进")],
            stop_reason=f"timeout_{timeout:.1f}s",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("专家执行异常 domain=%s err=%s", task.domain, type(exc).__name__, exc_info=True)
        report = SpecialistReport(
            task_id=task.task_id,
            domain=task.domain,
            status="error",
            summary_facts=[f"{label}暂时不可用。"],
            action_proposals=[ActionProposal(type="transfer_human", label="转人工跟进")],
            stop_reason=type(exc).__name__,
        )

    elapsed_ms = int((time.monotonic() - started) * 1000)
    report = report.model_copy(update={"elapsed_ms": elapsed_ms})
    verified, verdict = verify_specialist_report(report)
    if not verdict.passed:
        logger.warning(
            "专家汇报验真拦截 task=%s domain=%s reason=%s",
            task.task_id, task.domain, verdict.reason,
        )

    _emit_status({
        "task_id": task.task_id,
        "domain": task.domain,
        "label": label,
        "status": verified.status,
        "elapsed_ms": elapsed_ms,
    })
    return verified


async def run_specialist_node(state: dict) -> dict:
    """LangGraph 并发专家节点：接收 Send() 传入的最小化隔离负载。"""
    raw_task = state.get("specialist_task") or {}
    task = raw_task if isinstance(raw_task, SubTask) else SubTask.model_validate(raw_task)
    verified = await execute_specialist(
        task,
        user_id=str(state.get("user_id") or ""),
        conversation_id=int(state.get("conversation_id") or 0),
        user_memory_profile=str(state.get("user_memory_profile") or ""),
    )
    return {"specialist_reports": [verified.model_dump()]}
