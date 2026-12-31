import time

from langchain_core.messages import AIMessage

from app.config import settings
from app.core.execution_routes import VALID_EXECUTION_ROUTES

EXECUTION_ROUTES = VALID_EXECUTION_ROUTES


def route_by_request(state) -> str:
    """Read the one validated execution route from graph state."""
    route = state.get("execution_route")
    return route if route in EXECUTION_ROUTES else "clarify"


def route_ticket_preparation(state) -> str:
    if state.get("ticket_flow_status") == "cancelled":
        return "cancelled"
    return "clarify" if state.get("ticket_missing_fields") else "confirm"


def route_ticket_confirmation(state) -> str:
    return "execute" if state.get("ticket_confirmed") is True else "cancelled"


def route_ticket_execution(state) -> str:
    return "success" if state.get("ticket_created") is True else "failure"


def evidence_retry_block(state) -> str | None:
    """补检重试的确定性拦截原因(返回 None 表示可重试)。供 route_evidence_gate 与影子判定共用,
    保证「线上真重试」与「影子预估会重试」口径一致。基础设施故障/裁判故障/gap stop/轮次封顶/
    时间预算不足都不重试(fail-safe,循环 Spec §3.2 判定表)。"""
    if state.get("fallback_source") == "milvus_unavailable":
        return "milvus_unavailable"
    if (state.get("trace") or {}).get("self_check") == "证据自评失败":
        return "selfcheck_fault"
    if state.get("agentic_stop_reason"):
        return "gap_stop"
    if int(state.get("agentic_round") or 0) >= settings.agentic_rag_max_rounds:
        return "round_cap"
    deadline = float(state.get("agentic_deadline") or 0.0)
    if deadline and (deadline - time.monotonic()) < settings.agentic_rag_round_cost_seconds:
        return "time_budget"
    return None


def route_evidence_gate(state) -> str:
    """知识路证据闸路由(替代 confidence_gate 接线,旧函数保留供测试/回退):
    强→main_agent;开关开启且可重试→gap_rewrite 补检;其余→fallback_reply。
    开关关闭时与 confidence_gate 逐字节等价(D2)。"""
    if state.get("evidence_strong"):
        return "strong"
    if not settings.agentic_rag_enabled:
        return "weak"
    return "weak" if evidence_retry_block(state) else "retry"


def should_continue(state) -> str:
    """ReAct 停止条件:无 tool_calls 就收敛,步数封顶则强停,否则继续。

    只用步数封顶,不在这里卡 token。防打转靠的是步数:一步一次模型调用,数得清、好解释,
    各家 Agent SDK 给的也是 max_turns / max_iterations 这类步数上限。
    token 花销是另一件事——它管的是烧钱和撑爆上下文,不是死循环,阈值要按真实用量分布标定,
    归第 9 章的成本控制一起讲。混在这里卡,一次估偏就把工具链整条掐断,而且掐在模型
    已经决定调工具之后,用户只看到半句「我这就去查」。"""
    last = state["messages"][-1]
    has_tool_calls = isinstance(last, AIMessage) and bool(last.tool_calls)
    if not has_tool_calls:
        return "stop"
    if state.get("steps", 0) >= settings.max_agent_steps:
        return "stop"
    return "continue"


# ---------------- 售前导购子图条件边 ----------------

def route_presales_search(state) -> str:
    """候选检索后：有候选进入推荐，无候选/检索失败走保守话术。"""
    if state.get("presales_flow_status") in {"query_invalid", "search_failed"}:
        return "failed"
    if state.get("presales_sql_result_kind") == "aggregate":
        return "aggregate"
    if state.get("presales_parse_status") == "needs_clarification":
        return "clarify"
    return "recommend" if state.get("presales_candidates") else "no_candidate"


def route_presales_prepare(state) -> str:
    """上下文就绪后统一进入受控查询；列表/统计类型由校验后的 SQL 结果决定。"""
    if state.get("presales_flow_status") == "cancelled":
        return "cancelled"
    if state.get("presales_flow_status") == "query_invalid":
        return "failed"
    if state.get("presales_parse_status") == "needs_clarification":
        return "clarify"
    return "search"


def route_cart_selection(state) -> str:
    """加购选品消解后：选品就绪进入预览确认，否则返回选品提示。"""
    return "preview" if state.get("presales_flow_status") == "selection_ready" else "need_selection"


def route_cart_confirmation(state) -> str:
    """加购确认后：确认进入执行，取消进入取消答复。"""
    if state.get("cart_validation_status") == "unavailable":
        return "unavailable"
    return "execute" if state.get("presales_flow_status") == "executing" else "cancelled"


def route_cart_preview(state) -> str:
    return "unavailable" if state.get("cart_validation_status") == "unavailable" else "confirm"


def route_cart_execution(state) -> str:
    """意向单写入后：成功进入结果答复，失败进入失败转人工。"""
    if state.get("cart_validation_status") == "reconfirm":
        return "reconfirm"
    if state.get("cart_validation_status") == "unavailable":
        return "unavailable"
    return "success" if state.get("cart_created") is True else "failure"


# ---------------- 售后联合诊断子图条件边 ----------------

def route_after_sales_entry(state) -> str:
    """repair_or_warranty 入口分流：诊断开启走诊断子图，关闭回退既有 prepare_ticket（D2）。"""
    return "diagnosis" if settings.diagnosis_enabled else "fallback"


def route_diagnosis_prepare(state) -> str:
    """准备节点早退（取消/无订单/事实缺失）直接确定性答复；否则进入有界诊断决策。"""
    decision = state.get("diagnostic_decision") or {}
    return "reply" if decision.get("kind") in {"cancelled", "failed"} else "decide"
