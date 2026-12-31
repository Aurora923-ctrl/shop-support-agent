from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_dict(a: dict | None, b: dict | None) -> dict:
    """trace 累加 reducer:后写覆盖同键,其余合并;b 为 None 是重置哨兵。
    入口(_graph_input)每轮传 trace=None 清零本轮 trace——merge 通道塞 {} 清不掉
    (merge(旧,{})=旧),故用 None 触发重置,杜绝上一轮条件键跨轮残留。
    图内各节点写 trace 恒为真 dict(从不传 None),故 None 专属入口重置,不误伤累加。"""
    if b is None:
        return {}
    return {**(a or {}), **b}


def merge_reports(a: list | None, b: list | None) -> list:
    """多 Agent Fan-in 报告累加 reducer；b 为 None 是入口重置哨兵（同 merge_dict 约定）。"""
    if b is None:
        return []
    return [*(a or []), *(b or [])]


class ConversationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # 跨轮历史,checkpointer 续接
    summary: str            # 早期轮次滚动摘要(入口每轮从 conversations 加载)
    summary_upto_msg_id: int  # 摘要覆盖到的 MySQL 消息 id,滑窗从其后接原文
    layer1_from_msg_id: int   # 层1(原文)起点,此 id 之前渲染成半压形态
    user_memory_profile: str  # 跨会话长期画像(入口每轮从 MySQL 刷新,注入 _turn_context)
    user_id: str
    conversation_id: int
    run_id: str
    control_version: int
    route_source_layer: str  # state_rule | context_router | safe_fallback
    route_clarification: str
    entities: dict           # 模型候选实体，必须经过服务端校验
    resolved_query: str      # 上下文路由模型补全后的检索问句
    order_id: str          # refund_flow:抽到/点选回填的订单号
    order_data: dict       # refund_flow:query_order 查到的订单数据
    refund_items: list[dict]
    refund_item: dict
    refund_description: str
    refund_selection_cancelled: bool
    execution_route: str   # 唯一规范路由标签，由规则/模型提出并经服务端校验
    route_reason: str
    evidence: str          # 知识路编号证据文本
    citations: list        # 引用 chunk(前端可点)
    evidence_strong: bool  # 生成前证据闸信号
    evidence_confidence: float  # 正式置信度闸:四信号加权总分(0-1)
    fallback_source: str        # 兜底落池 source:retrieval_low_conf | self_check | milvus_unavailable
    retrieved_snapshot: list    # 召回快照(Top3 原文+得分):走了检索就有,落池/👎回捞共用
    answer: str            # 确定性节点产出的答复(agent 答复走流式,不落此字段)
    current_message_id: int  # 当前用户消息锚点,用于生成稳定的业务幂等键
    ticket_draft: dict       # 当前待补充/待确认的工单草稿
    ticket_missing_fields: list[str]  # 当前草稿真正缺失的业务字段
    ticket_flow_status: str  # idle/awaiting_fields/awaiting_confirmation/executing/completed/cancelled/failed
    ticket_origin_message_id: int  # 当前工单请求最初来自哪条用户消息
    ticket_confirmed: bool   # 仅严格 confirmed=true 时为真
    ticket_confirmation_valid: bool  # resume 形状是否是严格布尔确认
    ticket_error: str       # 确定性执行失败原因
    ticket_created: bool    # 本轮 create_ticket 已成功,走确定性答复而不再调模型
    ticket_no: str          # 本轮成功创建的工单号
    ticket_idempotency_key: str  # 工单级幂等键,恢复/重试沿用
    steps: int             # ReAct 步数(停止条件)
    tokens_used: int       # token 预算累加
    suggested_actions: list  # transfer_human 或 create_ticket；用户点击后才产生对应副作用
    direct_query_eligible: bool   # 本轮是否命中直查条件
    direct_query_reason: str      # 命中/回退原因，供 trace 与排障
    direct_query_tool_results: dict  # 直查工具原始结果，供模板与审计
    # 售前导购（独立命名空间，不读写 ticket_*/refund_* 字段）
    presales_fixed_ids: list[str]     # 点名对比等固定 ID 回查列表
    presales_parse_status: str        # ready/needs_clarification/failed
    presales_candidates: list[dict]   # 本轮候选商品事实（来自真实库）
    presales_flow_status: str         # idle/awaiting_preferences/selection_ready/need_selection/awaiting_confirmation/executing/completed/cancelled
    cart_selected_items: list[dict]   # 加购支路选中的 [{"product_id", "quantity"}]
    cart_draft: dict                  # 当前意向单快照
    cart_idempotency_key: str         # 意向单幂等键（前缀 cart:）
    cart_no: str                      # 成功写入后的意向单号
    cart_created: bool                # 本轮是否已成功写入
    cart_validation_status: str       # 空/ready/reconfirm/unavailable
    cart_price_changed: bool          # 重新确认卡提示：金额或草稿内容已变化
    presales_clarify_count: int       # 本请求链已澄清轮数
    presales_rank_scores: list[dict]  # 每候选四维分数与总分（trace 审计用）
    presales_query_context: list[str] # 最近最多三轮售前原始用户话语，仅本业务域复用
    presales_sql_status: str          # candidate/ready/empty/needs_clarification/rejected/failed/timeout
    presales_sql_result_kind: str     # products/aggregate，由服务端 AST 推导
    presales_sql_sort: list[dict]     # 服务端校验后的排序信息
    presales_sql_has_explicit_sort: bool  # SQL 是否包含用户显式排序
    presales_sql_aggregate: dict      # 校验后的统计结果和口径
    presales_sql_clarification: str   # 本链路一次性澄清问题
    presales_sql_error_code: str      # 安全的内部 reason code，不含数据库原始错误
    presales_kb_citations: list[dict] # 售前候选商品定向补齐的知识片段引用
    # 售后联合诊断（独立命名空间，不读写 ticket_*/refund_*/presales_*）
    diagnostic_flow_status: str       # idle/gathering/awaiting_order/troubleshooting_pending/troubleshooting_failed/resolution_ready/closed/cancelled/archived/failed
    diagnostic_case: dict             # 跨轮诊断帧：锁定订单/商品、事实、快照、已试步骤（旧 checkpoint 缺省按空 dict）
    diagnostic_decision: dict         # 本轮瞬态决策/早退标记；入口每轮清零，不跨轮保留
    # 跨流程前台所有权：同一时刻只有一个流程在等待用户（ticket/presales/diagnosis/空）。
    # 由 active_flow.track_active_flow() 在节点返回时统一维护；跨轮保留，入口不清零。
    active_flow: str
    # Agentic RAG 有界补检循环（P0-1，独立命名空间，不读写 presales_*/ticket_*/refund_*）
    agentic_round: int               # 已完成的补检轮次,0=首轮;入口每轮重置
    agentic_queries: list[str]       # 历史补检查询(去重与审计用,不含首轮标准问)
    agentic_hits: list[dict]         # 跨轮累积证据(合并去重后的有序集,供闸与 selfcheck 消费)
    agentic_pending_queries: list[str]  # gap_rewrite 产出、待下一轮 retrieve_knowledge 消费的补检查询(瞬态载体)
    agentic_stop_reason: str         # gap 判 stop 的原因(非空时 retrieve 空转、gate 落 weak);入口重置
    agentic_deadline: float          # 本轮补检时间预算截止(time.monotonic);入口重置,首轮检索时设定
    # 在线事务型多 Agent（复合跨领域只读并发会诊；全瞬态，不污染跨轮 checkpoint）
    multi_agent_tasks: list[dict]
    specialist_reports: Annotated[list[dict], merge_reports]
    trace: Annotated[dict, merge_dict]  # 留痕


# ── 状态字段归属契约 ────────────────────────────────────────────────────────
# 每个字段必须且只能属于下面两类之一（tests/graph/test_transient_state.py 守卫）：
#   TRANSIENT_DEFAULTS  瞬态：本轮输出通道/预算/中间结果，每轮入口由 _graph_input 复位；
#   PERSISTENT_KEYS     跨轮：由 checkpointer 续接，入口不重置，由所属流程自行维护。
# 新增字段忘记声明归属时，归属测试会直接失败，避免"忘了在入口清零导致上一轮结果串轮"。
TRANSIENT_DEFAULTS: dict[str, object] = {
    # 路由与直查（本轮判定结果）
    "route_source_layer": str,
    "route_clarification": str,
    "entities": dict,
    "resolved_query": str,
    "execution_route": str,
    "route_reason": str,
    "direct_query_eligible": bool,
    "direct_query_reason": str,
    "direct_query_tool_results": dict,
    # 退款准备（单轮内的只读选择结果）
    "order_id": str,
    "order_data": dict,
    "refund_items": list,
    "refund_item": dict,
    "refund_description": str,
    "refund_selection_cancelled": bool,
    # 知识路与答复输出
    "evidence": str,
    "citations": list,
    "evidence_strong": bool,
    "evidence_confidence": float,
    "fallback_source": str,
    "retrieved_snapshot": list,
    "answer": str,
    "suggested_actions": list,
    "steps": int,
    "tokens_used": int,
    # 工单本轮执行结果（草稿与流程状态跨轮保留）
    "ticket_confirmed": bool,
    "ticket_confirmation_valid": bool,
    "ticket_error": str,
    "ticket_created": bool,
    "ticket_no": str,
    # 加购本轮写入结果（草稿/确认卡跨轮保留）
    "cart_created": bool,
    "cart_no": str,
    "cart_idempotency_key": str,
    # 诊断本轮决策
    "diagnostic_decision": dict,
    # Agentic RAG 有界补检（本轮预算与进度）
    "agentic_round": int,
    "agentic_queries": list,
    "agentic_hits": list,
    "agentic_pending_queries": list,
    "agentic_stop_reason": str,
    "agentic_deadline": float,
    # 在线事务型多 Agent（本轮并发子任务与专家回传报告）
    "multi_agent_tasks": list,
    "specialist_reports": lambda: None,
    # merge_dict 通道：None 是重置哨兵
    "trace": lambda: None,
}

PERSISTENT_KEYS: frozenset[str] = frozenset({
    # 会话骨架（入口每轮按库刷新）
    "messages", "summary", "summary_upto_msg_id", "layer1_from_msg_id",
    "user_memory_profile",
    "user_id", "conversation_id", "run_id", "control_version", "current_message_id",
    # 工单草稿与流程状态
    "ticket_draft", "ticket_missing_fields", "ticket_flow_status",
    "ticket_origin_message_id",
    "ticket_idempotency_key",
    # 售前条件、候选、澄清链与加购确认卡
    "presales_fixed_ids", "presales_parse_status", "presales_candidates",
    "presales_flow_status", "cart_selected_items", "cart_draft",
    "cart_validation_status", "cart_price_changed",
    "presales_clarify_count", "presales_rank_scores",
    "presales_query_context", "presales_sql_status", "presales_sql_result_kind",
    "presales_sql_sort", "presales_sql_has_explicit_sort", "presales_sql_aggregate",
    "presales_sql_clarification", "presales_sql_error_code", "presales_kb_citations",
    # 售后诊断帧
    "diagnostic_flow_status", "diagnostic_case",
    # 跨流程前台所有权
    "active_flow",
})
