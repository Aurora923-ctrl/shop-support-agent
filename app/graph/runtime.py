import asyncio
import asyncmy
import logging
from uuid import uuid4
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.mysql.asyncmy import AsyncMySaver
from langgraph.types import Command

from app.config import settings
from app.core import budget, long_term_memory, memory, summarizer
from app.core.observability import attach_observability
from app.core.prompts import FALLBACK_REPLY_TEXT
from app.db import repository
from app.core import conversation_control
from app.core import handoff_application
from app.graph.build import build_graph
from app.graph.nodes import resolve_answer
from app.graph.state import TRANSIENT_DEFAULTS
from app.gateway.circuit import CircuitOpenError, find_circuit_open_error
from app.gateway.metrics import metrics

logger = logging.getLogger(__name__)

# 显式步数上限,不依赖 LangGraph 默认 25。知识路最坏路径(2 轮补检 + 满 ReAct 步数)约 23 步:
# route_request(1) + [retrieve/confidence/gap]×3(9) + main_agent×6/agent_tools×5(11)
# + log(1) ≈ 24;留余量取 40。循环本身由 agentic_round 封顶、ReAct 由 steps 封顶,此值仅作兜底保险丝。
RECURSION_LIMIT = 40

# 会流式吐答复 token 的节点(其余节点的模型调用 token 不进 delta)
ANSWER_NODES = {"main_agent", "synthesize_reports"}
# 确定性节点把答复写在 state['answer'],整块作为 delta 吐出
DETERMINISTIC_ANSWER_NODES = {
    "script_reply", "complaint_reply", "fallback_reply", "ticket_reply",
    "ticket_clarify_reply", "ticket_cancelled_reply", "ticket_failure_reply",
    "handoff_reply", "refund_reply", "refund_status_reply", "direct_query",
    "diagnosis_reply",
    # 售前：推荐/无候选/加购结果同样是确定性 answer，须整块吐 delta
    "recommend_reply", "no_candidate_reply", "presales_query_failed_reply",
    "cart_reply", "cart_failure_reply", "cart_unavailable_reply",
    "cart_cancelled_reply", "cart_selection_reply",
    # 2026-11-19 受限语义查询层：澄清话术/取消答复同为确定性 answer
    "presales_clarify_reply", "presales_clarify_cancelled_reply",
    "presales_aggregate_reply",
}
# 产出编号引用的检索节点。
CITATION_NODES = {"retrieve_knowledge", "synthesize_reports"}

_graph = None
_pool = None  # asyncmy 连接池,持有以免被 GC


class ConversationNotFound(Exception):
    pass


class PendingStateUnavailable(Exception):
    """The checkpoint could not be read, so a write-capable turn must not proceed."""


class PendingConfirmationRequired(Exception):
    def __init__(self, payload: dict | None = None):
        super().__init__("pending_confirmation")
        self.payload = payload or {}


def _degraded_state(cid: int, error: CircuitOpenError) -> dict:
    return {
        "conversation_id": cid,
        "answer": FALLBACK_REPLY_TEXT,
        "suggested_actions": [{"type": "transfer_human"}],
        "trace": {
            "degraded": True,
            "degraded_reason": "circuit_open",
            "upstream_purpose": error.purpose,
            "upstream_origin": error.origin,
        },
        "messages": [],
    }


async def _persist_degraded_answer(cid: int, answer: str, purpose: str,
                                   config: dict, state: dict,
                                   *, skip_message: bool = False) -> None:
    try:
        await get_graph().aupdate_state(
            config,
            {
                "messages": [AIMessage(content=answer)],
                "answer": answer,
                "suggested_actions": state["suggested_actions"],
                "trace": state["trace"],
            },
        )
    except Exception:
        logger.exception("降级答复写入 LangGraph checkpoint 失败 conv=%s", cid)
    if not skip_message:
        await repository.append_message(cid, "assistant", content=answer)
    metrics.increment(f"{purpose}.degraded")
    logger.warning("上游熔断,已降级 conv=%s purpose=%s", cid, purpose)


async def init_graph() -> None:
    """lifespan 起:开连接池 + 持久 checkpointer + setup + 编译图。

    用 asyncmy 连接池而非单连接:池在取连接前识别失效连接并重建,配合 pool_recycle
    主动回收,使 MySQL 重启/空闲断连后应用能自愈,不必重启进程。"""
    global _graph, _pool
    conn_kwargs = AsyncMySaver.parse_conn_string(settings.checkpointer_url)
    _pool = await asyncmy.create_pool(
        minsize=settings.checkpointer_pool_min,
        maxsize=settings.checkpointer_pool_max,
        pool_recycle=settings.checkpointer_pool_recycle,
        autocommit=True,
        **conn_kwargs,
    )
    checkpointer = AsyncMySaver(conn=_pool)
    await checkpointer.setup()
    # 编译时挂一次 Langfuse 回调,全图自动 trace(未配置时原样返回,零依赖)
    _graph = attach_observability(build_graph(checkpointer=checkpointer))
    logger.info("图已编译,checkpointer=mysql pool(min=%s,max=%s,recycle=%s)",
                settings.checkpointer_pool_min, settings.checkpointer_pool_max,
                settings.checkpointer_pool_recycle)


async def close_graph() -> None:
    global _graph, _pool
    if _pool is not None:
        _pool.close()
        await _pool.wait_closed()
        _pool = None
    _graph = None


def get_graph():
    if _graph is None:
        raise RuntimeError("图未初始化,应在 FastAPI lifespan 调 init_graph()")
    return _graph


async def get_turn_snapshot(conversation_id: int) -> dict:
    """👎 快照尽力回捞:读该会话 checkpointer 终态,返回最近一轮的用户问题与召回快照。
    调用方拿去比对被踩的 question,对得上才用快照——踩历史消息时快照可能已是别轮的,不硬塞。"""
    config = {"configurable": {"thread_id": str(conversation_id)}}
    st = await get_graph().aget_state(config)
    values = getattr(st, "values", None) or {}
    question = ""
    for m in reversed(values.get("messages", [])):
        if getattr(m, "type", "") == "human":
            question = m.content if isinstance(m.content, str) else ""
            break
    return {"question": question, "snapshot": values.get("retrieved_snapshot") or []}


def dedup_actions(actions: list) -> list:
    """跨多个 ReAct 轮次累积的 suggested_actions 可能重复(如 agent 多次提议
    create_ticket);按 type 去重,保留每种 type 首次出现的那条。"""
    seen = set()
    out = []
    for action in actions:
        t = action.get("type")
        if t in seen:
            continue
        seen.add(t)
        out.append(action)
    return out


def _without_lease_metadata(event: dict, lease) -> dict:
    if lease is None:
        event.pop("run_id", None)
        event.pop("control_version", None)
    return event


async def _ensure_conversation(user_id: str,
                               conversation_id: int | None) -> tuple[int, str, int, int]:
    """返回 (cid, summary, summary_upto_msg_id, layer1_from_msg_id):
    入口一次库读把摘要和两个分层锚点一并带出。"""
    if conversation_id is None:
        return await repository.create_conversation(user_id), "", 0, 0
    conv = await _owned_conversation(user_id, conversation_id)
    return (conversation_id, conv.summary or "",
            conv.summary_upto_msg_id or 0, conv.layer1_from_msg_id or 0)


async def _owned_conversation(user_id: str, conversation_id: int):
    """Return the conversation only when it belongs to the current user.

    Missing and foreign conversations intentionally share the same outward
    error so callers cannot enumerate another user's conversation IDs.
    """
    conv = await repository.get_conversation(conversation_id)
    if conv is None or not user_id or conv.user_id != user_id:
        raise ConversationNotFound(conversation_id)
    return conv


async def preflight_turn(user_id: str, conversation_id: int | None) -> dict:
    """Validate the request before FastAPI creates a streaming response.

    同时探测该会话是否有挂起的 interrupt：LangGraph 的语义是同一 thread 上
    新输入会丢弃挂起任务（不是排队）。有挂起时新消息须 409 让用户先处理确认卡，
    否则用户发一句话就把加购/工单确认卡悄悄作废了（浏览器实测踩坑）。
    """
    if conversation_id is None:
        return {"conversation_id": None, "control_mode": "bot", "control_version": 0,
                "pending_status": "none", "pending_interrupt": None}
    conv = await _owned_conversation(user_id, conversation_id)
    pending_state = await _read_pending_interrupt_state(conversation_id)
    payload = pending_state.get("payload") if pending_state["status"] == "present" else None
    return {
        "conversation_id": conv.id,
        "control_mode": conv.control_mode,
        "control_version": conv.control_version,
        "pending_status": pending_state["status"],
        "pending_interrupt": (payload.get("type", "unknown") if payload else None),
    }


async def _read_pending_interrupt_state(conversation_id: int) -> dict:
    """Return none/present/unavailable; checkpoint read failure is never interpreted as none."""
    try:
        snap = await get_graph().aget_state(
            {"configurable": {"thread_id": str(conversation_id)}})
    except Exception:
        logger.warning("pending interrupt 探测失败 conv=%s", conversation_id, exc_info=True)
        return {"status": "unavailable", "payload": None}
    for task in getattr(snap, "tasks", ()) or ():
        interrupts = getattr(task, "interrupts", None)
        if not interrupts:
            continue
        value = getattr(interrupts[0], "value", None)
        if not isinstance(value, dict) or not isinstance(value.get("type"), str):
            logger.error("pending interrupt 负载格式无效 conv=%s", conversation_id)
            return {"status": "unavailable", "payload": None}
        return {"status": "present", "payload": dict(value)}
    return {"status": "none", "payload": None}


def require_no_pending_confirmation(preflight: dict) -> None:
    if preflight.get("pending_status", "none") == "unavailable":
        raise PendingStateUnavailable()
    if preflight.get("pending_status", "none") == "present":
        raise PendingConfirmationRequired({
            "type": preflight.get("pending_interrupt") or "unknown"})


async def get_pending_interrupt(user_id: str, conversation_id: int) -> dict | None:
    """读取挂起 interrupt 的完整负载（type + orders/preview/items/item）。

    供历史回载恢复确认卡：刷新/切换会话后卡片若丢失，用户会被 /api/chat 的
    409 pending_confirmation 拦住却无卡可点。探测路径与 preflight_turn 一致；
    checkpoint 库不可用时返回 None，不阻塞历史展示（新消息路径仍由 preflight fail-closed）。
    """
    await _owned_conversation(user_id, conversation_id)
    state = await _read_pending_interrupt_state(conversation_id)
    return state["payload"] if state["status"] == "present" else None


async def _controlled_message(user_id: str, conversation_id: int, message: str,
                              client_message_id: str | None) -> dict:
    return await handoff_application.append_controlled_customer_message(
        user_id, conversation_id, client_message_id or uuid4().hex, message,
    )


async def _start_bot_run(user_id: str, conversation_id: int, message: str,
                         client_message_id: str | None):
    conv = await repository.get_conversation(conversation_id)
    if conv is None or getattr(conv, "user_id", user_id) != user_id:
        # Isolated runtime tests may mock creation/persistence without a DB row.
        # A freshly mocked id can also collide with an unrelated fixture row;
        # never let that row enter the control-plane transaction.
        msg_id = await repository.append_message(
            conversation_id, "user", content=message, sender_type="customer",
        )
        return msg_id, None, None
    request_id = client_message_id or uuid4().hex
    result = await handoff_application.begin_bot_turn(
        user_id, conversation_id, message, request_id,
    )
    if result["mode"] != "bot":
        raise handoff_application.HandoffError("conversation_controlled", 409)
    if result["duplicate"]:
        previous = (
            await handoff_application.get_bot_run_answer(conversation_id, result["run_id"])
            if result["run_id"] else None
        )
        if previous is not None:
            return result["message_id"], None, previous
        raise handoff_application.HandoffError("conversation_busy", 409)
    lease = result["lease"]
    if lease is None:
        raise RuntimeError("accepted bot turn has no process run lease")
    return result["message_id"], lease, None


def _graph_input(user_id: str, message: str, cid: int, msg_id: int,
                 summary: str, summary_upto: int, layer1_from: int = 0,
                 lease: conversation_control.RunLease | None = None,
                 user_memory_profile: str = "") -> dict:
    # 每轮瞬态字段由 state.TRANSIENT_DEFAULTS 统一复位（显式声明归属，新增字段漏声明会被
    # tests/graph/test_transient_state.py 拦下）。这里只放会话骨架与入口参数：
    # messages 有 add_messages reducer(追加=跨轮历史)；summary 与 user_memory_profile 每轮从库刷新；
    # current_message_id/run_id/control_version 是"触发本轮的消息"锚点，必须每轮覆盖。
    # 跨轮保留字段（工单/售前/诊断的草稿、流程状态、active_flow）不在 TRANSIENT_DEFAULTS 中，
    # 由 checkpointer 续接、所属流程节点自行维护。
    return {"messages": [HumanMessage(message, id=f"db-{msg_id}")], "user_id": user_id,
            "conversation_id": cid,
            "current_message_id": msg_id,
            "run_id": lease.run_id if lease else None,
            "control_version": lease.control_version if lease else 0,
            "summary": summary, "summary_upto_msg_id": summary_upto,
            "layer1_from_msg_id": layer1_from,
            "user_memory_profile": user_memory_profile,
            **{key: default() for key, default in TRANSIENT_DEFAULTS.items()}}


def _interrupt_payload(state: dict):
    """从终态提取中断负载(整个 __interrupt__[0].value:含 type + orders/preview 等);
    无中断返回 None。中断负载不仅限于订单选择器,负载透传、消费方按 type 分发。"""
    intr = state.get("__interrupt__")
    if not intr:
        return None
    return intr[0].value


async def _final_state(cid: int) -> dict:
    """流式跑完后从 checkpointer 取终态。astream 不返回终态,分层判断要靠它。"""
    snap = await get_graph().aget_state({"configurable": {"thread_id": str(cid)}})
    return snap.values if snap else {}


def _ticket_success_state(state: dict, ticket_no: str) -> dict:
    answer = f"已为您创建工单，工单号是 {ticket_no}，请留意后续联系。"
    messages = list(state.get("messages") or [])
    if not any(getattr(m, "type", "") == "ai" and getattr(m, "content", "") == answer
               for m in messages):
        messages.append(AIMessage(content=answer))
    return {
        **state,
        "messages": messages,
        "answer": answer,
        "ticket_created": True,
        "ticket_no": ticket_no,
        "ticket_error": "",
        "ticket_draft": {},
        "ticket_missing_fields": [],
        "ticket_flow_status": "completed",
        "suggested_actions": [],
        "trace": {**(state.get("trace") or {}),
                  "ticket_recovery": "committed_result_restored"},
    }


async def recover_ticket_confirmation(user_id: str, conversation_id: int) -> dict | None:
    """Recover an already committed ticket from its checkpointed operation key."""
    await _owned_conversation(user_id, conversation_id)
    config = {"configurable": {"thread_id": str(conversation_id)}}
    try:
        snap = await get_graph().aget_state(config)
        state = getattr(snap, "values", None) or {}
        status = state.get("ticket_flow_status")
        key = state.get("ticket_idempotency_key")
        tasks = getattr(snap, "tasks", ()) or ()
        pending_kind = None
        for task in tasks:
            interrupts = getattr(task, "interrupts", None)
            if interrupts:
                value = getattr(interrupts[0], "value", None)
                pending_kind = value.get("type") if isinstance(value, dict) else "unknown"
                break
        if pending_kind is not None and pending_kind != "confirm_ticket":
            return None
        if status not in {"executing", "completed", "completed_with_pending", "failed"} or not key:
            return None
        if pending_kind is None and not state.get("ticket_created"):
            return None
        row = await repository.get_ticket_operation_by_idempotency_key(
            conversation_id, key, user_id)
        if row is None:
            return None
        draft = state.get("ticket_draft") or {}
        if draft:
            material_snapshot = {
                "ticket_type": draft.get("ticket_type", "咨询"),
                "description": draft.get("description", ""),
                "origin_message_id": int(state.get("ticket_origin_message_id") or 0),
                "issue_index": 0,
            }
            ticket_no = await repository.get_ticket_by_idempotency_key(
                conversation_id, key, str(material_snapshot["description"]),
                str(material_snapshot["ticket_type"]), material_snapshot, user_id,
            )
            if ticket_no is None:
                return None
        else:
            if not state.get("ticket_created") or row["ticket_no"] != state.get("ticket_no"):
                return None
            ticket_no = row["ticket_no"]
        recovered = _ticket_success_state(state, ticket_no)
        try:
            await get_graph().aupdate_state(config, {
                "messages": recovered["messages"],
                "answer": recovered["answer"],
                "ticket_created": True,
                "ticket_no": ticket_no,
                "ticket_error": "",
                "ticket_draft": {},
                "ticket_missing_fields": [],
                "ticket_flow_status": recovered["ticket_flow_status"],
                "suggested_actions": recovered["suggested_actions"],
                "trace": recovered["trace"],
            })
        except Exception:
            logger.exception("工单已提交但 checkpoint 恢复写入失败 conv=%s", conversation_id)
        return recovered
    except Exception:
        logger.exception("按原操作键恢复工单失败 conv=%s", conversation_id)
        return None


async def _rollback_turn(cid: int, msg_id: int, config: dict,
                         user_id: str | None = None,
                         lease: conversation_control.RunLease | None = None) -> None:
    """图执行失败(非熔断)的轮次回滚:把两个存储恢复到轮前状态,如同这轮没发生。

    checkpointer 侧:已完成 super-step 的 checkpoint 可能已残留本轮入口 HumanMessage
    及中途节点消息——从 db-{msg_id} 锚点起的消息全部 RemoveMessage;标量通道下轮
    入口 _graph_input 会重置,无需处理。仅当 checkpoint 可读且没有工单/意向单写入标记
    时才清理；状态不可读或已进入写节点时保留原始对话，交由原操作键恢复。
    MySQL 侧:物理删除本轮落的 user 消息。
    两段各自吞异常记日志:清理失败不能掩盖原始业务异常,也不能改变其异常类型。"""
    anchor = f"db-{msg_id}"
    try:
        snap = await get_graph().aget_state(config)
        values = getattr(snap, "values", None) or {}
        ticket_status = values.get("ticket_flow_status")
        presales_status = values.get("presales_flow_status")
        ticket_may_have_written = (
            bool(values.get("ticket_created"))
            or ticket_status in {"executing", "completed", "completed_with_pending", "failed"}
            or bool((values.get("trace") or {}).get("ticket_execute"))
        )
        cart_may_have_written = (
            bool(values.get("cart_created"))
            or presales_status in {"executing", "completed"}
            or bool((values.get("trace") or {}).get("cart_execute"))
        )
        if ticket_may_have_written or cart_may_have_written:
            logger.error("轮次已进入写入或结果未知，保留原消息与 checkpoint conv=%s msg=%s",
                         cid, msg_id)
            return
        msgs = values.get("messages") or []
        start = next((i for i, m in enumerate(msgs)
                      if getattr(m, "id", None) == anchor), None)
        if start is not None:
            stale = [m for m in msgs[start:] if getattr(m, "id", None)]
            if stale:
                await get_graph().aupdate_state(
                    config, {"messages": [RemoveMessage(id=m.id) for m in stale]})
    except Exception:
        logger.exception("checkpointer 轮次回滚失败 conv=%s msg=%s", cid, msg_id)
        # Checkpoint 不可读无法证明副作用未启动；保留原操作锚点供后续核对。
        return
    try:
        if user_id is not None and lease is not None:
            await handoff_application.delete_bot_turn(
                user_id, cid, msg_id, lease.run_id, lease.control_version,
            )
        else:
            await repository.delete_message(cid, msg_id)
    except Exception:
        logger.exception("MySQL user 消息回滚失败 conv=%s msg=%s", cid, msg_id)


async def _preserve_partial_turn(
    cid: int, msg_id: int | None, config: dict, answer: str,
    user_id: str | None = None,
    lease: conversation_control.RunLease | None = None,
) -> bool:
    """Persist visible output and replace the failed checkpoint tail with an incomplete turn."""
    graph = get_graph()
    messages = []
    try:
        snap = await graph.aget_state(config)
        values = getattr(snap, "values", None) or {}
        messages = values.get("messages") or []
        if msg_id is None:
            for message in reversed(messages):
                message_id = getattr(message, "id", None)
                if isinstance(message_id, str) and message_id.startswith("db-"):
                    try:
                        msg_id = int(message_id[3:])
                    except ValueError:
                        pass
                    break
    except Exception:
        logger.exception("读取部分答复 checkpoint 失败 conv=%s msg=%s", cid, msg_id)

    saved = False
    if msg_id is not None and lease is not None and user_id is not None:
        try:
            saved = await handoff_application.append_partial_bot_reply(
                user_id, cid, answer, lease.run_id, lease.control_version,
            ) is not None
        except Exception:
            logger.exception("部分答复写入 MySQL 失败 conv=%s msg=%s", cid, msg_id)
    elif msg_id is not None:
        try:
            await repository.append_message(
                cid, "assistant", content=answer, is_partial=True)
            saved = True
        except Exception:
            logger.exception("部分答复写入 MySQL 失败 conv=%s msg=%s", cid, msg_id)

    try:
        anchor = f"db-{msg_id}" if msg_id is not None else None
        start = next(
            (i for i, m in enumerate(messages)
             if anchor and getattr(m, "id", None) == anchor),
            None,
        )
        if start is None:
            logger.error("部分答复 checkpoint 缺少本轮用户锚点 conv=%s msg=%s",
                         cid, msg_id)
        else:
            stale = [
                RemoveMessage(id=m.id)
                for m in messages[start + 1:]
                if getattr(m, "id", None)
            ]
            partial = AIMessage(
                content=f"{answer}\n\n[本轮答复因异常中断，内容不完整]",
                id=f"partial-{msg_id}",
                additional_kwargs={"is_partial": True},
            )
            await graph.aupdate_state(config, {"messages": [*stale, partial]})
    except Exception:
        logger.exception("部分答复 checkpoint 同步失败 conv=%s msg=%s", cid, msg_id)
    return saved


async def _cleanup_aborted_stream(
    cid: int, msg_id: int | None, config: dict, visible_parts: list[str],
    user_id: str | None = None,
    lease: conversation_control.RunLease | None = None,
) -> None:
    """Clean up a disconnected stream without yielding into a closed response."""
    if visible_parts:
        await _preserve_partial_turn(
            cid, msg_id, config, "".join(visible_parts), user_id, lease,
        )
    elif msg_id is not None:
        await _rollback_turn(cid, msg_id, config, user_id, lease)


async def settle_layers(cid: int, state: dict | None,
                        summary_upto: int, layer1_from: int) -> None:
    """轮末结算分层:层 1 超预算就把起点往后挪一批。

    纯计算,不调模型,不阻塞。挪一次挪到位、两次之间不动——边界稳住,渲染才逐字节
    稳定,前缀缓存才保得住;每轮微调等于每轮重写中间内容,缓存天天作废。

    state 传 None 时自己去 checkpointer 取(流式路径拿不到终态)。整段吞异常:
    这是轮末的锦上添花,不能影响已经发出去的回复。"""
    try:
        if state is None:
            state = await _final_state(cid)
        msgs = (state or {}).get("messages") or []
        if not msgs:
            return
        l1_budget = int(budget.compute().sliding * settings.layer1_ratio)
        _, layer1_tok = memory.layer_tokens(msgs, summary_upto, layer1_from)
        if layer1_tok <= l1_budget:
            return
        new_from = memory.next_layer1_from(msgs, summary_upto, l1_budget)
        if new_from > layer1_from:
            await repository.update_layer1_from(cid, new_from)
            logger.info("层1 降级 conv=%s %s→%s(层1 %s > 预算 %s)",
                        cid, layer1_from, new_from, layer1_tok, l1_budget)
    except Exception:
        logger.exception("分层结算失败 conv=%s(不影响本轮回复)", cid)


async def _answer_already_persisted(
    conversation_id: int, user_message_id: int, answer: str,
) -> bool:
    """Avoid a second row when a graph node already committed this turn."""
    try:
        messages = await repository.list_dialog_messages(conversation_id)
        return any(
            getattr(message, "id", 0) > user_message_id
            and message.role == "assistant"
            and (message.content or "") == answer
            for message in messages
        )
    except Exception:
        logger.exception("检查 assistant 留痕失败 conv=%s msg=%s",
                         conversation_id, user_message_id)
        return False


async def run_turn(user_id, message, conversation_id, client_message_id=None) -> dict:
    """非流式:落 user 消息 → ainvoke → 返回终态(供 /api/agent、eval)。遇 interrupt 带 orders。"""
    cid, summary, upto, layer1 = await _ensure_conversation(user_id, conversation_id)
    conv = None if conversation_id is None else await _owned_conversation(user_id, cid)
    if getattr(conv, "control_mode", "bot") != "bot":
        result = await _controlled_message(user_id, cid, message, client_message_id)
        return {
            "conversation_id": cid,
            "state": {
                "messages": [], "answer": "消息已进入人工会话，请等待客服回复。",
                "suggested_actions": [], "service_mode": result["mode"],
                "handoff_id": result.get("handoff_id"),
                "message_id": result["message"]["id"],
            },
            "interrupt": None,
        }
    msg_id, lease, prior_answer = await _start_bot_run(
        user_id, cid, message, client_message_id,
    )
    if prior_answer is not None:
        return {
            "conversation_id": cid,
            "state": {"messages": [], "answer": prior_answer["content"],
                      "suggested_actions": [], "service_mode": "bot",
                      "message_id": msg_id},
            "interrupt": None,
        }
    # langfuse_session_id 让同一会话多轮在 Langfuse 界面串成一组(未挂回调时无害)
    user_memory_profile = await long_term_memory.load_profile_context(user_id)
    config = {"configurable": {"thread_id": str(cid)},
              "metadata": {"langfuse_session_id": str(cid)}}
    try:
        try:
            final = await get_graph().ainvoke(
                _graph_input(
                    user_id, message, cid, msg_id, summary, upto, layer1, lease,
                    user_memory_profile=user_memory_profile,
                ),
                config,
            )
        except Exception as exc:
            circuit_error = find_circuit_open_error(exc)
            if circuit_error is None:
                await _rollback_turn(cid, msg_id, config, user_id, lease)
                raise
            final = _degraded_state(cid, circuit_error)
            if lease is not None:
                await conversation_control.require_run(lease)
                if not await _answer_already_persisted(
                        cid, msg_id, final["answer"]):
                    await handoff_application.append_bot_reply(
                        user_id, cid, final["answer"], lease.run_id,
                        lease.control_version,
                    )
            else:
                await repository.append_message(
                    cid, "assistant", content=final["answer"],
                )
            await _persist_degraded_answer(
                cid, final["answer"], circuit_error.purpose, config, final,
                skip_message=True,
            )
            return {"conversation_id": cid, "state": final, "interrupt": None}
        if lease is not None:
            await conversation_control.require_run(lease)
            answer = resolve_answer(final)
            if not await _answer_already_persisted(cid, msg_id, answer):
                await handoff_application.append_bot_reply(
                    user_id, cid, answer, lease.run_id, lease.control_version,
                )
    except (conversation_control.RunInvalidated, handoff_application.HandoffError):
        return {"conversation_id": cid, "state": {
            "answer": "", "service_mode": "human", "messages": [],
            "suggested_actions": [],
        }, "interrupt": None}
    finally:
        if lease is not None:
            await conversation_control.release_run(lease)
    await settle_layers(cid, final, upto, layer1)  # 层1 超预算就降级一批(纯计算)
    await summarizer.maybe_schedule_summary(cid)   # 轮后触发检查(后台跑,不阻塞返回)
    long_term_memory.schedule_memory_update(user_id, cid)  # 异步防抖抽取长期记忆
    return {"conversation_id": cid, "state": final, "interrupt": _interrupt_payload(final)}


async def resume_turn(user_id: str, conversation_id: int, resume_value,
                      expected_control_version: int | None = None) -> dict:
    """非流式续跑(供 /api/agent、eval):Command(resume) 回填后跑到下一个中断或结束。"""
    conv = await _owned_conversation(user_id, conversation_id)
    version = (expected_control_version if expected_control_version is not None
               else conv.control_version)
    lease = await handoff_application.acquire_bot_resume(
        user_id, conversation_id, version,
    )
    config = {"configurable": {"thread_id": str(conversation_id)},
              "metadata": {"langfuse_session_id": str(conversation_id)},
              "recursion_limit": RECURSION_LIMIT}
    try:
        if lease is not None:
            await get_graph().aupdate_state(config, {
                "run_id": lease.run_id, "control_version": lease.control_version,
                "user_id": user_id,
            })
        final = await get_graph().ainvoke(Command(resume=resume_value), config)
    except Exception as exc:
        if lease is not None and not await conversation_control.is_run_valid(lease):
            return {"conversation_id": conversation_id, "state": {
                "answer": "", "messages": [], "suggested_actions": [],
                "service_mode": "human",
            }, "interrupt": None}
        circuit_error = find_circuit_open_error(exc)
        if circuit_error is None:
            final = await recover_ticket_confirmation(user_id, conversation_id)
            if final is None:
                raise
            answer = final["answer"]
            try:
                if lease is not None:
                    await conversation_control.require_run(lease)
                    if not await _answer_already_persisted(conversation_id, 0, answer):
                        await handoff_application.append_bot_reply(
                            user_id, conversation_id, answer, lease.run_id,
                            lease.control_version,
                        )
                else:
                    await repository.append_message(
                        conversation_id, "assistant", content=answer,
                    )
            except Exception:
                logger.exception("工单已恢复但对话答复保存失败 conv=%s", conversation_id)
            circuit_error = None
        if circuit_error is not None:
            final = _degraded_state(conversation_id, circuit_error)
            if lease is not None:
                await handoff_application.append_bot_reply(
                    user_id, conversation_id, final["answer"], lease.run_id,
                    lease.control_version,
                )
            else:
                await repository.append_message(
                    conversation_id, "assistant", content=final["answer"],
                )
            await _persist_degraded_answer(
                conversation_id, final["answer"], circuit_error.purpose,
                config, final, skip_message=True,
            )
            return {"conversation_id": conversation_id, "state": final,
                    "interrupt": None}
    finally:
        if lease is not None:
            await conversation_control.release_run(lease)
    await summarizer.maybe_schedule_summary(conversation_id)
    long_term_memory.schedule_memory_update(user_id, conversation_id)
    return {"conversation_id": conversation_id, "state": final,
            "interrupt": _interrupt_payload(final)}


async def _stream_chunks(cid: int, stream_source,
                         lease: conversation_control.RunLease | None):
    iterator = get_graph().astream(
        stream_source,
        {"configurable": {"thread_id": str(cid)},
         "metadata": {"langfuse_session_id": str(cid)},
         "recursion_limit": RECURSION_LIMIT},
        stream_mode=["messages", "updates", "custom"],
    ).__aiter__()
    next_chunk = None
    try:
        while True:
            if lease is not None:
                await conversation_control.require_run(lease)
            if next_chunk is None:
                next_chunk = asyncio.create_task(iterator.__anext__())
            if lease is None:
                try:
                    yield await next_chunk
                except StopAsyncIteration:
                    return
                next_chunk = None
                continue
            invalidated = asyncio.create_task(lease.invalidated_event.wait())
            done, _ = await asyncio.wait(
                {next_chunk, invalidated},
                timeout=0.15,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if invalidated in done and lease.invalidated:
                next_chunk.cancel()
                await asyncio.gather(next_chunk, return_exceptions=True)
                next_chunk = None
                raise conversation_control.RunInvalidated(lease.run_id)
            invalidated.cancel()
            await asyncio.gather(invalidated, return_exceptions=True)
            if next_chunk in done:
                try:
                    yield next_chunk.result()
                except StopAsyncIteration:
                    return
                next_chunk = None
    finally:
        if next_chunk is not None:
            next_chunk.cancel()
            await asyncio.gather(next_chunk, return_exceptions=True)
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()


async def _stream_events(cid: int, stream_source,
                         lease: conversation_control.RunLease | None = None,
                         user_id: str | None = None) -> AsyncIterator[dict]:
    """astream 多模式 → 事件 dict。stream_source 为 _graph_input(...)(新一轮)或 Command(resume=...)(续跑)。
    遇 interrupt(updates 块含 __interrupt__,Task 1 冒烟钉死)→ 吐 interrupt 事件并结束本次流
    (前端点选后走 /api/actions/resume 续流)。"""
    config = {"configurable": {"thread_id": str(cid)},
              "metadata": {"langfuse_session_id": str(cid)}}
    actions: list = []
    answer_started = False
    try:
        async for mode, chunk in _stream_chunks(cid, stream_source, lease):
            if mode == "messages":
                msg, meta = chunk
                if meta.get("langgraph_node") in ANSWER_NODES:
                    text = msg.content if isinstance(msg.content, str) else ""
                    if text:
                        answer_started = True
                        yield {
                            "type": "delta", "text": text,
                            "run_id": lease.run_id if lease else None,
                            "control_version": lease.control_version if lease else None,
                        }
            elif mode == "custom":
                if isinstance(chunk, dict) and chunk.get("type") == "subagent_status":
                    yield chunk
            elif mode == "updates":
                if "__interrupt__" in chunk:
                    payload = chunk["__interrupt__"][0].value
                    ev = {"type": "interrupt", "kind": payload.get("type", ""),
                          "conversation_id": cid}
                    if lease is not None:
                        ev.update(run_id=lease.run_id,
                                  control_version=lease.control_version)
                    if payload.get("type") == "select_refund_item":
                        ev["kind"] = "select_refund_item"
                    for k in ("orders", "preview", "items", "item", "prefill", "message", "cases"):
                        if payload.get(k) is not None:
                            ev[k] = payload[k]
                    yield ev
                    return
                for node, upd in chunk.items():
                    if not isinstance(upd, dict):
                        continue
                    if node in DETERMINISTIC_ANSWER_NODES and upd.get("answer"):
                        answer_started = True
                        yield {
                            "type": "delta", "text": upd["answer"],
                            "run_id": lease.run_id if lease else None,
                            "control_version": lease.control_version if lease else None,
                        }
                    if node == "synthesize_reports" and not answer_started:
                        msgs = upd.get("messages") or []
                        if msgs:
                            fallback_text = getattr(msgs[-1], "content", "")
                            if isinstance(fallback_text, str) and fallback_text:
                                answer_started = True
                                yield {
                                    "type": "delta", "text": fallback_text,
                                    "run_id": lease.run_id if lease else None,
                                    "control_version": lease.control_version if lease else None,
                                }
                    if node in CITATION_NODES and upd.get("citations"):
                        yield {"type": "citations", "items": upd["citations"]}
                    if node == "agent_tools":
                        for m in upd.get("messages", []):
                            name = getattr(m, "name", None)
                            if name and name != "submit_refund":
                                yield {"type": "tool", "name": name}
                    if node == "execute_ticket" and upd.get("ticket_created"):
                        yield {"type": "tool", "name": "create_ticket"}
                    if upd.get("suggested_actions"):
                        actions.extend(upd["suggested_actions"])
    except conversation_control.RunInvalidated:
        yield {"type": "handoff_interrupted", "conversation_id": cid}
        return
    except Exception as exc:
        circuit_error = find_circuit_open_error(exc)
        if circuit_error is None:
            raise
        if answer_started:
            metrics.increment("chat.degraded_after_delta")
            raise circuit_error from exc
        state = _degraded_state(cid, circuit_error)
        if lease is not None and user_id is not None:
            try:
                await conversation_control.require_run(lease)
                await handoff_application.append_bot_reply(
                    user_id, cid, state["answer"], lease.run_id, lease.control_version,
                )
                await _persist_degraded_answer(
                    cid, state["answer"], circuit_error.purpose, config, state,
                    skip_message=True,
                )
            except (conversation_control.RunInvalidated,
                    handoff_application.HandoffError):
                yield {"type": "handoff_interrupted", "conversation_id": cid}
                return
        else:
            await _persist_degraded_answer(cid, state["answer"], circuit_error.purpose,
                                           config, state)
        yield {"type": "degraded"}
        yield {
            "type": "delta", "text": state["answer"],
            "run_id": lease.run_id if lease else None,
            "control_version": lease.control_version if lease else None,
        }
        yield {"type": "actions", "items": state["suggested_actions"]}
        yield {
            "type": "done", "conversation_id": cid,
            "run_id": lease.run_id if lease else None,
            "control_version": lease.control_version if lease else None,
        }
        return
    if actions:
        yield {"type": "actions", "items": dedup_actions(actions)}
    yield {
        "type": "done", "conversation_id": cid,
        "run_id": lease.run_id if lease else None,
        "control_version": lease.control_version if lease else None,
    }


async def stream_turn(user_id, message, conversation_id, client_message_id=None) -> AsyncIterator[dict]:
    """流式:落 user 消息 → astream 多模式 → 事件 dict(供 /api/chat 转 SSE)。"""
    cid, summary, upto, layer1 = await _ensure_conversation(user_id, conversation_id)
    conv = None if conversation_id is None else await _owned_conversation(user_id, cid)
    if conv is not None and getattr(conv, "control_mode", "bot") != "bot":
        result = await _controlled_message(user_id, cid, message, client_message_id)
        yield {"type": "handoff_message", "conversation_id": cid,
               "message_id": result["message"]["id"], "control_mode": result["mode"],
               "handoff_id": result.get("handoff_id")}
        yield {"type": "done", "conversation_id": cid}
        return
    lease = None
    try:
        msg_id, lease, prior_answer = await _start_bot_run(
            user_id, cid, message, client_message_id,
        )
    except handoff_application.HandoffError as exc:
        if exc.code != "conversation_controlled":
            raise
        result = await _controlled_message(user_id, cid, message, client_message_id)
        yield {"type": "handoff_message", "conversation_id": cid,
               "message_id": result["message"]["id"], "control_mode": result["mode"],
               "handoff_id": result.get("handoff_id")}
        yield {"type": "done", "conversation_id": cid}
        return
    if prior_answer is not None:
        yield {"type": "delta", "text": prior_answer["content"]}
        yield {"type": "done", "conversation_id": cid}
        return
    user_memory_profile = await long_term_memory.load_profile_context(user_id)
    config = {"configurable": {"thread_id": str(cid)},
              "metadata": {"langfuse_session_id": str(cid)}}
    degraded = False
    visible_parts: list[str] = []
    try:
        async for ev in _stream_events(
                cid, _graph_input(
                    user_id, message, cid, msg_id, summary, upto, layer1, lease,
                    user_memory_profile=user_memory_profile,
                ), lease, user_id):
            if ev["type"] == "degraded":
                degraded = True
            else:
                if ev["type"] == "delta":
                    visible_parts.append(ev["text"])
                    _without_lease_metadata(ev, lease)
                yield ev
                if ev["type"] == "handoff_interrupted":
                    return
    except Exception as exc:
        if visible_parts and (
            lease is None or await conversation_control.is_run_valid(lease)
        ):
            saved = await _preserve_partial_turn(
                cid, msg_id, config, "".join(visible_parts), user_id, lease)
            yield {"type": "partial_error", "conversation_id": cid, "saved": saved}
            return
        # No answer reached the browser, so this attempt is safe to roll back.
        if find_circuit_open_error(exc) is None:
            await _rollback_turn(cid, msg_id, config, user_id, lease)
        raise
    except (asyncio.CancelledError, GeneratorExit):
        await _cleanup_aborted_stream(cid, msg_id, config, visible_parts, user_id, lease)
        raise
    finally:
        if lease is not None:
            await conversation_control.release_run(lease)
    if degraded:
        return
    await settle_layers(cid, None, upto, layer1)   # 流式拿不到终态,内部自取
    await summarizer.maybe_schedule_summary(cid)   # 流吐完再触发(后台跑,不阻塞)
    long_term_memory.schedule_memory_update(user_id, cid)  # 异步防抖抽取长期记忆


async def stream_resume(
    user_id: str, conversation_id: int, resume_value,
    expected_control_version: int | None = None,
) -> AsyncIterator[dict]:
    """前端点选订单后续跑同一会话的暂停流(Command(resume) 续 astream,事件与 stream_turn 同构)。"""
    conv = await _owned_conversation(user_id, conversation_id)
    version = (expected_control_version if expected_control_version is not None
               else conv.control_version)
    lease = await handoff_application.acquire_bot_resume(
        user_id, conversation_id, version,
    )
    config = {"configurable": {"thread_id": str(conversation_id)},
              "recursion_limit": RECURSION_LIMIT}
    visible_parts: list[str] = []
    degraded = False
    try:
        if lease is not None:
            await get_graph().aupdate_state(config, {
                "run_id": lease.run_id, "control_version": lease.control_version,
                "user_id": user_id,
            })
        async for ev in _stream_events(
                conversation_id, Command(resume=resume_value), lease, user_id):
            if ev["type"] == "degraded":
                degraded = True
            else:
                if ev["type"] == "delta":
                    visible_parts.append(ev["text"])
                    _without_lease_metadata(ev, lease)
                yield ev
                if ev["type"] == "handoff_interrupted":
                    return
    except Exception:
        recovered = await recover_ticket_confirmation(user_id, conversation_id)
        if recovered is not None:
            answer = recovered["answer"]
            if not visible_parts:
                try:
                    if lease is not None:
                        await conversation_control.require_run(lease)
                        if not await _answer_already_persisted(conversation_id, 0, answer):
                            await handoff_application.append_bot_reply(
                                user_id, conversation_id, answer, lease.run_id,
                                lease.control_version,
                            )
                    else:
                        await repository.append_message(
                            conversation_id, "assistant", content=answer,
                        )
                except Exception:
                    logger.exception("工单已恢复但对话答复保存失败 conv=%s",
                                     conversation_id)
                yield {"type": "tool", "name": "create_ticket"}
                yield {"type": "delta", "text": answer}
            yield {
                "type": "done", "conversation_id": conversation_id,
                "run_id": lease.run_id if lease else None,
                "control_version": lease.control_version if lease else None,
            }
            return
        if visible_parts and (lease is None or await conversation_control.is_run_valid(lease)):
            saved = await _preserve_partial_turn(
                conversation_id, None, config, "".join(visible_parts), user_id, lease)
            yield {
                "type": "partial_error",
                "conversation_id": conversation_id,
                "saved": saved,
            }
            return
        raise
    except (asyncio.CancelledError, GeneratorExit):
        await _cleanup_aborted_stream(
            conversation_id, None, config, visible_parts, user_id, lease)
        raise
    finally:
        await conversation_control.release_run(lease)
    if degraded:
        return
    await summarizer.maybe_schedule_summary(conversation_id)
    long_term_memory.schedule_memory_update(user_id, conversation_id)
