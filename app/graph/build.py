from langgraph.graph import END, START, StateGraph

from app.agents import dispatch as ma_dispatch
from app.agents import specialists as ma_specialists
from app.agents import synthesizer as ma_synthesizer
from app.graph import diagnosis_flow, direct_query, nodes, presales_flow, refund_flow
from app.graph.routing import (
    route_after_sales_entry,
    route_diagnosis_prepare,
    route_evidence_gate,
    route_by_request,
    route_cart_confirmation,
    route_cart_execution,
    route_cart_preview,
    route_cart_selection,
    route_presales_prepare,
    route_presales_search,
    route_ticket_confirmation,
    route_ticket_execution,
    route_ticket_preparation,
    should_continue,
)
from app.graph.active_flow import track_active_flow
from app.graph.route_contract import route_targets
from app.graph.state import ConversationState


def _builder() -> StateGraph:
    b = StateGraph(ConversationState)

    # 节点统一定义 + 统一经 track_active_flow 包装：节点返回后自动维护"唯一前台流程"。
    def add(name: str, fn) -> None:
        b.add_node(name, track_active_flow(fn))
    # 节点
    add("route_request", nodes.route_request)
    add("retrieve_knowledge", nodes.retrieve_knowledge)
    add("confidence_check", nodes.confidence_check)  # 实体节点(trace 门控);判断在其后条件边
    add("gap_rewrite", nodes.gap_rewrite)  # P0-1 有界补检:缺口分析→补检查询(模型只填槽)
    add("main_agent", nodes.main_agent)
    add("agent_tools", nodes.agent_tools)
    add("direct_query", direct_query.direct_query)
    add("prepare_ticket", nodes.prepare_ticket)
    add("ticket_clarify_reply", nodes.ticket_clarify_reply)
    add("confirm_ticket", nodes.confirm_ticket)
    add("execute_ticket", nodes.execute_ticket)
    add("ticket_reply", nodes.ticket_reply)
    add("ticket_cancelled_reply", nodes.ticket_cancelled_reply)
    add("ticket_failure_reply", nodes.ticket_failure_reply)
    add("handoff_reply", nodes.handoff_reply)
    add("complaint_reply", nodes.complaint_reply)
    add("script_reply", nodes.script_reply)
    add("fallback_reply", nodes.fallback_reply)
    add("select_refund_order", refund_flow.select_refund_order)
    add("select_refund_status_order", refund_flow.select_refund_status_order)
    add("refund_status_reply", refund_flow.refund_status_reply)
    add("select_refund_item", refund_flow.select_refund_item)
    add("collect_refund_description", refund_flow.collect_refund_description)
    add("refund_reply", refund_flow.refund_reply)
    # 售后联合诊断子图（场景 1 硬件故障）：只读诊断 + 权益快照 + 门禁预填动作移交
    add("after_sales_entry", diagnosis_flow.after_sales_entry)
    add("diagnosis_prepare", diagnosis_flow.prepare_diagnosis)
    add("diagnosis_decide", diagnosis_flow.decide_diagnosis)
    add("diagnosis_reply", diagnosis_flow.diagnosis_reply)
    # 售前导购子图（咨询流与加购流在入口彻底分流）
    add("prepare_presales_query", presales_flow.prepare_presales_query)
    add("presales_clarify_reply", presales_flow.presales_clarify_reply)
    add("presales_clarify_cancelled_reply", presales_flow.presales_clarify_cancelled_reply)
    add("presales_aggregate_reply", presales_flow.presales_aggregate_reply)
    add("search_candidates", presales_flow.search_candidates)
    add("recommend_reply", presales_flow.recommend_reply)
    add("no_candidate_reply", presales_flow.no_candidate_reply)
    add("presales_query_failed_reply", presales_flow.presales_query_failed_reply)
    add("prepare_cart_selection", presales_flow.prepare_cart_selection)
    add("cart_selection_reply", presales_flow.cart_selection_reply)
    add("prepare_cart_confirmation", presales_flow.prepare_cart_confirmation)
    add("confirm_cart", presales_flow.confirm_cart)
    add("cart_reconfirm", presales_flow.confirm_cart)
    add("execute_cart", presales_flow.execute_cart)
    add("cart_reply", presales_flow.cart_reply)
    add("cart_failure_reply", presales_flow.cart_failure_reply)
    add("cart_unavailable_reply", presales_flow.cart_unavailable_reply)
    add("cart_cancelled_reply", presales_flow.cart_cancelled_reply)
    # 在线事务型多 Agent：并发只读专家扇出 + 代码验真 + 统一汇总
    add("dispatch_specialists", ma_dispatch.dispatch_node)
    add("run_specialist", ma_specialists.run_specialist_node)
    add("synthesize_reports", ma_synthesizer.synthesize_node)
    add("log", nodes.log_node)

    # 骨架:状态规则/单次上下文路由判断 → 唯一出口分流（映射由路由契约表生成，见 route_contract.py）
    b.add_edge(START, "route_request")
    b.add_conditional_edges("route_request", route_by_request, route_targets())
    # 建工单从 ReAct 环抽出:准备 → 澄清或确认 → 确认后单次写入 → 确定性出口
    b.add_conditional_edges("prepare_ticket", route_ticket_preparation, {
        "clarify": "ticket_clarify_reply",
        "confirm": "confirm_ticket",
        "cancelled": "ticket_cancelled_reply",
    })
    b.add_conditional_edges("confirm_ticket", route_ticket_confirmation, {
        "execute": "execute_ticket",
        "cancelled": "ticket_cancelled_reply",
    })
    b.add_conditional_edges("execute_ticket", route_ticket_execution, {
        "success": "ticket_reply",
        "failure": "ticket_failure_reply",
    })
    # 商品级退款只读准备，业务写入由独立 API 完成。
    b.add_edge("select_refund_order", "select_refund_item")
    b.add_edge("select_refund_item", "collect_refund_description")
    b.add_edge("collect_refund_description", "refund_reply")
    b.add_edge("refund_reply", "log")
    b.add_edge("select_refund_status_order", "refund_status_reply")
    b.add_edge("refund_status_reply", "log")
    # 售后联合诊断：repair_or_warranty 入口按开关分流；诊断子图确定性早退或进决策，最终统一 log
    b.add_conditional_edges("after_sales_entry", route_after_sales_entry, {
        "diagnosis": "diagnosis_prepare",
        "fallback": "prepare_ticket",
    })
    b.add_conditional_edges("diagnosis_prepare", route_diagnosis_prepare, {
        "decide": "diagnosis_decide",
        "reply": "diagnosis_reply",
    })
    b.add_edge("diagnosis_decide", "diagnosis_reply")
    b.add_edge("diagnosis_reply", "log")
    # 售前导购咨询流：条件/上下文准备 → MySQL 检索/统计 → 推荐/聚合/无候选 → log。
    b.add_conditional_edges("prepare_presales_query", route_presales_prepare, {
        "clarify": "presales_clarify_reply",
        "search": "search_candidates",
        "cancelled": "presales_clarify_cancelled_reply",
        "aggregate": "presales_aggregate_reply",
        "failed": "presales_query_failed_reply",
    })
    b.add_conditional_edges("search_candidates", route_presales_search, {
        "recommend": "recommend_reply",
        "no_candidate": "no_candidate_reply",
        "aggregate": "presales_aggregate_reply",
        "clarify": "presales_clarify_reply",
        "failed": "presales_query_failed_reply",
    })
    # 推荐/对比纯咨询直接结束，不再经过加购分支
    b.add_edge("recommend_reply", "log")
    # 售前意向交易流：选品指代消解与权威回查 → 预览确认 → 核价幂等写库
    b.add_conditional_edges("prepare_cart_selection", route_cart_selection, {
        "preview": "prepare_cart_confirmation",
        "need_selection": "cart_selection_reply",
    })
    b.add_conditional_edges("prepare_cart_confirmation", route_cart_preview, {
        "confirm": "confirm_cart",
        "unavailable": "cart_unavailable_reply",
    })
    b.add_conditional_edges("confirm_cart", route_cart_confirmation, {
        "execute": "execute_cart",
        "cancelled": "cart_cancelled_reply",
        "unavailable": "cart_unavailable_reply",
    })
    b.add_conditional_edges("execute_cart", route_cart_execution, {
        "success": "cart_reply",
        "failure": "cart_failure_reply",
        "reconfirm": "cart_reconfirm",
        "unavailable": "cart_unavailable_reply",
    })
    b.add_conditional_edges("cart_reconfirm", route_cart_confirmation, {
        "execute": "execute_cart",
        "cancelled": "cart_cancelled_reply",
        "unavailable": "cart_unavailable_reply",
    })
    # 知识路:检索 → 生成前证据闸
    b.add_edge("retrieve_knowledge", "confidence_check")
    b.add_conditional_edges("confidence_check", route_evidence_gate, {
        "strong": "main_agent",
        "retry": "gap_rewrite",
        "weak": "fallback_reply",
    })
    b.add_edge("gap_rewrite", "retrieve_knowledge")  # 补检回边:轮次感知检索+合并(≤2 轮)
    # 主力 Agent ReAct 环
    b.add_conditional_edges("main_agent", should_continue, {
        "continue": "agent_tools",
        "stop": "log",
    })
    b.add_edge("agent_tools", "main_agent")
    # 直查节点确定性产出答复，复用 log 落库后结束。
    b.add_edge("direct_query", "log")
    # 多 Agent 并发扇出（Send）→ Fan-in 汇总 → log（空列表防御性直达 synthesize_reports）
    b.add_conditional_edges(
        "dispatch_specialists", ma_dispatch.fan_out_sends,
        ["run_specialist", "synthesize_reports"],
    )
    b.add_edge("run_specialist", "synthesize_reports")
    b.add_edge("synthesize_reports", "log")
    # 确定性出口 → 日志 → END
    b.add_edge("ticket_clarify_reply", "log")
    b.add_edge("ticket_cancelled_reply", "log")
    b.add_edge("ticket_failure_reply", "log")
    b.add_edge("handoff_reply", "log")
    b.add_edge("complaint_reply", "log")
    b.add_edge("script_reply", "log")
    b.add_edge("fallback_reply", "log")
    b.add_edge("ticket_reply", "log")
    # 售前导购确定性出口 → 日志
    b.add_edge("presales_clarify_reply", "log")
    b.add_edge("presales_clarify_cancelled_reply", "log")
    b.add_edge("presales_aggregate_reply", "log")
    b.add_edge("no_candidate_reply", "log")
    b.add_edge("presales_query_failed_reply", "log")
    b.add_edge("cart_selection_reply", "log")
    b.add_edge("cart_cancelled_reply", "log")
    b.add_edge("cart_failure_reply", "log")
    b.add_edge("cart_unavailable_reply", "log")
    b.add_edge("cart_reply", "log")
    b.add_edge("log", END)
    return b


def build_graph(checkpointer=None):
    return _builder().compile(checkpointer=checkpointer)
