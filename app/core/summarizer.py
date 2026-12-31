"""后台滚动摘要:轮结束后按层 2 用量触发,asyncio 后台跑,不阻塞当轮回复。

摘要文本和覆盖边界统一保存在 conversations,每次将旧摘要与新对话压成一份当前摘要。
失败只 log 不重试:触发条件仍满足,下一轮自然重来。"""
import asyncio
import logging
import time

from pydantic import BaseModel, Field

from app.config import settings
from app.core import budget, llm, long_term_memory, memory
from app.core.llm import get_chat_model
from app.core.prompts import SUMMARY_PROMPT
from app.db import repository

logger = logging.getLogger(__name__)

_running: dict[int, asyncio.Task] = {}   # cid -> 在跑任务(防抖:在跑不重复起)


class _Summary(BaseModel):
    summary: str = Field(description="截至当前的对话滚动摘要,只含事实与诉求")


async def summarize_dialog(old_summary: str, dialog: str) -> str:
    """把旧摘要与新增对话合并成一份当前摘要。严格 JSON(structured output)。"""
    model = llm.structured(_Summary, slot="summary")
    r: _Summary = await (SUMMARY_PROMPT | model).ainvoke(
        {"old_summary": old_summary or "(无)", "dialog": dialog})
    return (r.summary or "").strip()


async def run_summary(conversation_id: int) -> None:
    """任务体:读消息 → 算边界 → 更新滚动摘要。异常往外抛,由 done 回调统一 log。"""
    t0 = time.monotonic()
    conv = await repository.get_conversation(conversation_id)
    if conv is None:
        return
    msgs = await repository.list_dialog_messages(conversation_id)
    old_upto = conv.summary_upto_msg_id or 0
    # 摘要吃的就是层 2,边界就是层 1 起点,不另算一套。以前这里按轮数算边界,那是双层
    # 时代的规则:滑窗写死 3000 token 时,「留最近 K 轮、更早的压掉」和看用量是一回事。
    # 改成从窗口倒推之后两者脱节,按轮数那条每次都伸得更远,一口把还在层 1 的内容吞掉。
    boundary = conv.layer1_from_msg_id or 0
    if boundary <= old_upto:
        logger.info("summary skip conv=%s 层2 是空的(边界=%s upto=%s)",
                    conversation_id, boundary, old_upto)
        return
    seg = [m for m in msgs if old_upto < m.id <= boundary]
    # 滚动摘要压掉层 2 原文前，先触发一次长期记忆紧急快照，避免偏好/关键事件在压缩中丢失
    if seg and conv.user_id:
        long_term_memory.schedule_emergency_snapshot(conv.user_id, conversation_id, seg)
    dialog = "\n".join(
        f"{'用户' if m.role == 'user' else '客服(未完成)' if getattr(m, 'is_partial', False) else '客服'}:"
        f"{m.content}" for m in seg if m.content)
    logger.info("summary start conv=%s msgs=%s upto %s->%s",
                conversation_id, len(seg), old_upto, boundary)
    summary = await summarize_dialog(conv.summary or "", dialog)
    if not summary:
        raise ValueError("摘要为空,放弃更新")
    await repository.update_conversation_summary(conversation_id, summary, boundary)
    logger.info("summary done conv=%s upto=%s len=%s cost=%.0fms",
                conversation_id, boundary, len(summary), (time.monotonic() - t0) * 1000)


async def _should_summarize(conversation_id: int, conv) -> bool:
    """要不要更新滚动摘要:层 2 超预算才更新,只有这一条判据。

    层 2 装的就是「降级下来、还没压」的那批,它超了预算才轮到摘要出手。以前还并着
    一条「新增满 N 条就压」的定时器,那是双层时代的规则,留到三层里会坏事:层 2 刚
    装进东西就被它清空,中间层等于白设。压缩是成本不是美德,装得下就别压。

    判据看用量不数条数。工具结果压根不落 messages 表,数条数看不见它涨,而工具越
    密集的会话恰恰涨得最快。"""
    upto = conv.summary_upto_msg_id or 0
    layer1_from = conv.layer1_from_msg_id or 0
    if layer1_from <= upto:                      # 层 2 是空的,没有可压的
        return False
    msgs = await repository.list_dialog_messages(conversation_id)
    layer2_tok = memory.chars_to_tokens(
        sum(len(m.content or "") for m in msgs if upto < m.id <= layer1_from))
    l2_budget = int(budget.compute().sliding * (1 - settings.layer1_ratio))
    if layer2_tok <= l2_budget:
        return False
    logger.info("summary trigger conv=%s 层2 约%s token > 预算 %s",
                conversation_id, layer2_tok, l2_budget)
    return True


async def maybe_schedule_summary(conversation_id: int) -> None:
    """轮结束后调用:新增消息数达阈值且无在跑任务 → create_task 后台跑,不 await(不阻塞回复)。
    本函数在用户回复路径上,任何异常只 log 不外抛(触发条件仍在,下一轮重来)。"""
    try:
        if conversation_id in _running:
            return
        conv = await repository.get_conversation(conversation_id)
        if conv is None:
            return
        if not await _should_summarize(conversation_id, conv):
            return
        # 上面两个 await 期间可能有并发触发已入表(TOCTOU),入表前再查一次防双起
        if conversation_id in _running:
            return
        task = asyncio.create_task(run_summary(conversation_id))
        _running[conversation_id] = task

        def _done(t: asyncio.Task) -> None:
            if _running.get(conversation_id) is t:   # 只清自己,防误清后来者
                _running.pop(conversation_id, None)
            if not t.cancelled() and t.exception() is not None:
                logger.error("summary failed conv=%s", conversation_id, exc_info=t.exception())

        task.add_done_callback(_done)
    except Exception:
        logger.exception("summary trigger check failed conv=%s", conversation_id)
