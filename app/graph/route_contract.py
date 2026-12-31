"""路由契约表：18 条 execution_route 的唯一事实来源。

每条路由声明：入口节点、业务副作用级别、该副作用靠什么机制确认、失败时的确定性出口。
build.py 的条件边映射由本表生成（不再手写字典），拓扑测试保证：
- 契约恰好覆盖全部执行路由（无遗漏、无多余）；
- 每个入口节点与出口节点都真实存在于编译后的图中；
- 带写副作用的路由不能被"无确认"放行。
"""
from dataclasses import dataclass
from typing import Literal

SideEffect = Literal["none", "read", "write"]
Confirmation = Literal["none", "interrupt", "api_token", "explicit_command"]


@dataclass(frozen=True)
class RouteContract:
    entry_node: str               # 路由命中后的第一个节点
    side_effect: SideEffect       # none=纯答复；read=只读查询/准备；write=会产生业务写入
    confirmation: Confirmation    # 写操作的确认机制：interrupt / api_token / explicit_command
    failure_exit: str             # 失败时的确定性出口节点；空串表示无独立出口（答复/直查内部兜底）
    description: str


ROUTE_CONTRACTS: dict[str, RouteContract] = {
    "order_status_lookup": RouteContract(
        "direct_query", "read", "none", "",
        "本人订单状态直查：确定性模板答复，不经过模型"),
    "logistics_status_lookup": RouteContract(
        "direct_query", "read", "none", "",
        "本人订单物流直查：确定性模板答复，不经过模型"),
    "ticket_status_lookup": RouteContract(
        "main_agent", "read", "none", "",
        "工单进度查询：只读工具，主 Agent 答复"),
    "create_ticket": RouteContract(
        "prepare_ticket", "write", "interrupt", "ticket_failure_reply",
        "建工单：先补字段再确认卡，确认后单次写入"),
    "transfer_human": RouteContract(
        "handoff_reply", "write", "explicit_command", "",
        "转人工：只响应明确的转人工命令，写入人工任务"),
    "complaint": RouteContract(
        "complaint_reply", "none", "none", "",
        "投诉：固定话术指引，不产生业务写入"),
    "refund_status_lookup": RouteContract(
        "select_refund_status_order", "read", "none", "refund_status_reply",
        "退款进度查询：只读案件状态"),
    "policy_search": RouteContract(
        "retrieve_knowledge", "read", "none", "fallback_reply",
        "政策/规则检索：RAG 证据闸 + 兜底"),
    "refund_application_prepare": RouteContract(
        "select_refund_order", "write", "api_token", "refund_reply",
        "商品级退款：会话图只做只读准备，真正写入由独立 API 凭一次性授权令牌完成"),
    "after_sales_status_lookup": RouteContract(
        "main_agent", "read", "none", "",
        "售后状态查询：只读工具，主 Agent 答复"),
    "repair_or_warranty": RouteContract(
        "after_sales_entry", "read", "none", "diagnosis_reply",
        "售后联合诊断：只读排障与权益判断，需要建单时交给建工单流程"),
    "add_to_cart": RouteContract(
        "prepare_cart_selection", "write", "interrupt", "cart_failure_reply",
        "加购：选品/数量 → 确认卡 → 确认后单次写入意向单"),
    "product_knowledge": RouteContract(
        "retrieve_knowledge", "read", "none", "fallback_reply",
        "商品知识检索：RAG 证据闸 + 兜底"),
    "product_recommendation": RouteContract(
        "prepare_presales_query", "read", "none", "presales_query_failed_reply",
        "售前导购：受控只读 Text-to-SQL + 确定性排序，写入仅在加购流程"),
    "multi_intent_dispatch": RouteContract(
        "dispatch_specialists", "read", "none", "fallback_reply",
        "复合跨领域只读并发会诊：仅只读专家并发查证，写操作只产出提案交回确认流"),
    "business_fallback": RouteContract(
        "main_agent", "read", "none", "",
        "业务兜底：只读工具 + 主 Agent 答复，不允许直接写"),
    "chitchat": RouteContract(
        "script_reply", "none", "none", "",
        "寒暄：固定话术"),
    "clarify": RouteContract(
        "script_reply", "none", "none", "",
        "路由不确定：追问澄清，绝不进入 Agent/工具链"),
}


def route_targets() -> dict[str, str]:
    """供 add_conditional_edges 使用的 route → 入口节点 映射。"""
    return {route: contract.entry_node for route, contract in ROUTE_CONTRACTS.items()}