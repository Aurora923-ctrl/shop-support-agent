"""跨会话长期记忆主引擎（在线多租户电商客服专用）。

核心设计（与本地文件型 Coding Agent 记忆差异化）：
1. 双存储分离：MySQL 存结构化画像（支持 ADD/UPDATE/INVALIDATE 冲突消解与审计版本），
   Milvus 存跨会话情节向量（强制按 user_id 标量隔离 + 时间衰减，不可用自动降级 MySQL）。
2. 权威事实红线：订单状态、退款金额、实时价格、库存、物流单号等动态业务数据严禁写入长期记忆。
3. 异步治理（借鉴 DeerFlow）：PII 脱敏前置 + 过滤 tool_calls + 轻量 Pre-screen 门控 +
   按 (user_id, conversation_id) 独立防抖 + 滚动摘要压缩前紧急快照。
4. Prompt Cache 保护：读取的长期画像注入动态材料块（_turn_context），不污染静态 SystemMessage。
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from app.config import settings
from app.core import llm, long_term_memory_vector, trust_boundary
from app.core.prompts import MEMORY_EXTRACT_PROMPT
from app.db import memory_repository, repository

logger = logging.getLogger(__name__)

# ---------- PII 脱敏（正则确定性清洗，零模型开销） ----------

_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_ID_CARD_RE = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
_BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def redact_pii(text: str) -> str:
    """对手机号、身份证号、银行卡号、邮箱进行确定性脱敏，禁止原始 PII 落入长期记忆。"""
    if not text:
        return ""
    out = _PHONE_RE.sub(r"\1****\2", text)
    out = _ID_CARD_RE.sub("[ID_REDACTED]", out)
    out = _BANK_CARD_RE.sub("[CARD_REDACTED]", out)
    out = _EMAIL_RE.sub("[EMAIL_REDACTED]", out)
    return out


# ---------- 权威事实红线（阻止动态业务数据进入长期记忆） ----------

_DYNAMIC_BUSINESS_PATTERNS = (
    # 订单/物流实时状态
    re.compile(r"(订单|包裹|快递|物流).{0,6}(已发货|未发货|运输中|派送中|已签收|已取消|待付款|已退款)"),
    re.compile(r"(运单号|快递单号|物流单号)\s*[:：]?\s*[A-Za-z0-9]{6,}"),
    # 商品实时价格/库存（刻意不拦“预算500”这种用户偏好）
    re.compile(r"(售价|单价|现价|活动价|到手价|原价|库存|剩余库存)\s*(?:为|是|:|：)?\s*[¥￥]?\d+"),
    re.compile(r"(退款金额|实付金额|订单金额)\s*(?:为|是|:|：)?\s*[¥￥]?\d+"),
    re.compile(r"(有货|无货|缺货|售罄|库存\d+件)"),
)

_FORBIDDEN_PROFILE_KEYS = frozenset({
    "order_status", "order_id", "tracking_no", "logistics_status",
    "product_price", "price", "stock", "inventory", "refund_amount",
    "订单状态", "订单号", "物流状态", "运单号", "商品价格", "售价", "库存", "退款金额",
})


def is_dynamic_business_fact(text: str, *, memory_key: str = "") -> bool:
    """权威事实红线检查：返回 True 表示属于易变业务事实，禁止写入长期记忆。"""
    key_norm = (memory_key or "").strip().lower()
    if key_norm in _FORBIDDEN_PROFILE_KEYS:
        return True
    if not text:
        return False
    return any(p.search(text) for p in _DYNAMIC_BUSINESS_PATTERNS)


# ---------- 轻量 Pre-screen 门控（过滤纯寒暄/短确认，降低提取成本与记忆污染） ----------

_TRIVIAL_UTT_RE = re.compile(
    r"^(你好|您好|在吗|在不在|谢谢|感谢|好的|好哒|行|嗯|哦|明白|知道了|收到|ok|okay|thanks|thx|拜拜|再见)[\s!！。.~～?？]*$",
    re.IGNORECASE,
)


def prescreen_dialog(user_utterances: list[str]) -> bool:
    """判断这批用户发言是否包含值得提取长期记忆的信号。"""
    meaningful_chars = 0
    for utt in user_utterances:
        cleaned = (utt or "").strip()
        if not cleaned or _TRIVIAL_UTT_RE.match(cleaned):
            continue
        meaningful_chars += len(cleaned)
    return meaningful_chars >= 6


# ---------- 结构化抽取 Schema ----------

class ProfileOperation(BaseModel):
    operation: Literal["ADD", "UPDATE", "INVALIDATE"] = Field(
        description="ADD=新增偏好; UPDATE=覆盖更新同 key 旧偏好; INVALIDATE=用户明确取消/否定旧偏好"
    )
    category: Literal[
        "shopping_preference", "device_context", "service_preference", "constraint"
    ] = Field(description="画像类别")
    memory_key: str = Field(description="简洁稳定的英文或中文键名，如 budget / excluded_brand / phone_os")
    memory_value: str = Field(default="", description="偏好值；INVALIDATE 时可为空")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class EpisodeItem(BaseModel):
    episode_type: Literal["aftersales", "complaint", "presales", "preference_event"]
    summary: str = Field(description="一句话概括跨会话仍有价值的历史事件（不含动态价格/订单状态/PII）")


class MemoryExtractionResult(BaseModel):
    profile_ops: list[ProfileOperation] = Field(default_factory=list)
    episodes: list[EpisodeItem] = Field(default_factory=list)


# ---------- 格式化与读取 ----------

_CATEGORY_LABELS = {
    "shopping_preference": "购物偏好",
    "device_context": "设备/场景",
    "service_preference": "服务偏好",
    "constraint": "明确禁忌/约束",
}


def format_profile_context(profiles: list) -> str:
    """将 MySQL 查出的用户画像按稳定顺序格式化为紧凑文本块（供注入 _turn_context）。"""
    if not profiles:
        return ""
    lines = ["## 客户长期画像(跨会话偏好参考;订单/价格/库存/保修以实时查询为准)"]
    for item in profiles:
        cat_label = _CATEGORY_LABELS.get(item.category, item.category)
        lines.append(f"- [{cat_label}] {item.memory_key}: {item.memory_value}")
    text = "\n".join(lines)
    if settings.trust_boundary_enabled:
        return trust_boundary.fence(text, "memory", max_chars=1200)
    return text


async def load_profile_context(user_id: str) -> str:
    """入口读取：从 MySQL 加载当前用户活跃画像并格式化；异常静默降级为空串不阻塞主流程。"""
    if not settings.ltm_enabled or not user_id:
        return ""
    try:
        rows = await memory_repository.list_active_profiles(
            user_id, limit=settings.ltm_profile_max_items
        )
        return format_profile_context(rows)
    except Exception:
        logger.warning("load_profile_context failed user=%s", user_id, exc_info=True)
        return ""


async def recall_user_episodes(
    user_id: str,
    query: str,
    *,
    top_k: int | None = None,
) -> list[dict]:
    """按需检索用户跨会话情节记忆：优先 Milvus（按 user_id 强隔离），不可用自动降级 MySQL。"""
    if not settings.ltm_enabled or not user_id or not (query or "").strip():
        return []
    k = top_k or settings.ltm_episode_top_k
    try:
        return await long_term_memory_vector.search_episodes(user_id, query, top_k=k)
    except Exception:
        logger.warning(
            "Milvus episodic search unavailable, falling back to MySQL user=%s",
            user_id,
            exc_info=True,
        )
        try:
            return await memory_repository.search_episodes_fallback(user_id, query, limit=k)
        except Exception:
            logger.warning("MySQL episodic fallback failed user=%s", user_id, exc_info=True)
            return []


# ---------- 提取与写入 ----------

def _format_existing_profiles_for_prompt(profiles: list) -> str:
    if not profiles:
        return "(无)"
    return "\n".join(
        f"- ({p.category}) {p.memory_key} = {p.memory_value}" for p in profiles
    )


async def extract_and_apply(
    user_id: str,
    conversation_id: int,
    messages: list,
) -> dict:
    """执行一次完整的长期记忆抽取与落库（脱敏 → 门控 → 结构化抽取 → 红线校验 → 双写）。"""
    if not settings.ltm_enabled or not user_id or not messages:
        return {"skipped": True, "reason": "disabled_or_empty"}

    # 仅保留 user 与最终 assistant 文本，剔除 tool 消息与工具调用中间态（借鉴 DeerFlow）
    user_utterances: list[str] = []
    dialog_lines: list[str] = []
    for m in messages:
        role = getattr(m, "role", None) or getattr(m, "type", "")
        if role not in {"user", "assistant", "human", "ai"}:
            continue
        if getattr(m, "tool_calls", None):
            continue
        content = getattr(m, "content", None)
        if not isinstance(content, str) or not content.strip():
            continue
        safe_content = redact_pii(content.strip())
        if role in {"user", "human"}:
            user_utterances.append(safe_content)
            dialog_lines.append(f"用户: {safe_content}")
        else:
            dialog_lines.append(f"客服: {safe_content}")

    if not prescreen_dialog(user_utterances):
        return {"skipped": True, "reason": "prescreen_filtered"}

    existing_profiles = await memory_repository.list_active_profiles(
        user_id, limit=settings.ltm_profile_max_items
    )
    model = llm.structured(MemoryExtractionResult, slot="summary")
    result: MemoryExtractionResult = await (MEMORY_EXTRACT_PROMPT | model).ainvoke({
        "existing_profiles": _format_existing_profiles_for_prompt(existing_profiles),
        "dialog": "\n".join(dialog_lines[-20:]),
    })

    profile_applied = 0
    profile_blocked = 0
    for op in result.profile_ops:
        clean_val = redact_pii(op.memory_value)
        if op.operation != "INVALIDATE" and is_dynamic_business_fact(
            clean_val, memory_key=op.memory_key
        ):
            profile_blocked += 1
            logger.info(
                "ltm authority guard blocked profile user=%s key=%s",
                user_id, op.memory_key,
            )
            continue
        res = await memory_repository.apply_profile_operation(
            user_id=user_id,
            operation=op.operation,
            category=op.category,
            memory_key=op.memory_key,
            memory_value=clean_val,
            confidence=op.confidence,
            source_conversation_id=conversation_id,
        )
        if res.get("action") != "noop":
            profile_applied += 1

    episode_created = 0
    episode_blocked = 0
    for ep in result.episodes:
        clean_summary = redact_pii(ep.summary)
        if is_dynamic_business_fact(clean_summary):
            episode_blocked += 1
            logger.info("ltm authority guard blocked episode user=%s", user_id)
            continue
        row, created = await memory_repository.create_episode(
            user_id=user_id,
            conversation_id=conversation_id,
            episode_type=ep.episode_type,
            summary=clean_summary,
        )
        if row is not None and created:
            episode_created += 1
            try:
                await long_term_memory_vector.upsert_episode(
                    episode_id=row.id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    episode_type=row.episode_type,
                    summary=row.summary,
                    created_ts=int(time.time()),
                )
                await memory_repository.mark_episode_vectorized(row.id, "done")
            except Exception:
                logger.warning(
                    "ltm vector upsert failed episode_id=%s, kept in MySQL",
                    row.id, exc_info=True,
                )
                await memory_repository.mark_episode_vectorized(row.id, "failed")

    return {
        "skipped": False,
        "profile_applied": profile_applied,
        "profile_blocked": profile_blocked,
        "episode_created": episode_created,
        "episode_blocked": episode_blocked,
    }


# ---------- 异步防抖调度器 & 压缩前紧急快照 ----------

_debounce_tasks: dict[tuple[str, int], asyncio.Task] = {}
_emergency_tasks: set[asyncio.Task] = set()


def _max_msg_id(messages: list) -> int:
    ids = [getattr(m, "id", None) for m in messages]
    return max((int(i) for i in ids if isinstance(i, int) and i > 0), default=0)


async def _run_debounced(user_id: str, conversation_id: int, delay: float) -> None:
    try:
        if delay > 0:
            await asyncio.sleep(delay)
        conv = await repository.get_conversation(conversation_id)
        upto = getattr(conv, "ltm_extracted_upto_msg_id", None) or 0
        msgs = await repository.list_dialog_messages(conversation_id)
        if not msgs:
            return
        # 仅切水位线之后的增量消息，杜绝旧轮消息被反复送进 LLM 抽取
        incremental = [
            m for m in msgs
            if not isinstance(getattr(m, "id", None), int) or m.id > upto
        ]
        if not incremental:
            return
        stats = await extract_and_apply(user_id, conversation_id, incremental[-20:])
        new_upto = _max_msg_id(incremental)
        if new_upto > upto:
            await repository.update_ltm_extracted_upto(conversation_id, new_upto)
        logger.info(
            "ltm debounced extraction done user=%s conv=%s upto %s->%s stats=%s",
            user_id, conversation_id, upto, new_upto, stats,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception(
            "ltm debounced extraction failed user=%s conv=%s",
            user_id, conversation_id,
        )


def schedule_memory_update(user_id: str, conversation_id: int) -> None:
    """轮结束后调用：按 (user_id, conversation_id) 防抖调度异步提取，不阻塞主链路。"""
    if not settings.ltm_enabled or not user_id or not conversation_id:
        return
    key = (user_id, conversation_id)
    prev = _debounce_tasks.get(key)
    if prev is not None and not prev.done():
        prev.cancel()

    task = asyncio.create_task(
        _run_debounced(user_id, conversation_id, settings.ltm_debounce_seconds)
    )
    _debounce_tasks[key] = task

    def _cleanup(t: asyncio.Task) -> None:
        if _debounce_tasks.get(key) is t:
            _debounce_tasks.pop(key, None)

    task.add_done_callback(_cleanup)


def schedule_emergency_snapshot(
    user_id: str,
    conversation_id: int,
    messages: list,
) -> None:
    """滚动摘要压掉 Layer 2 消息前触发的紧急快照（借鉴 DeerFlow summarization_hook）。"""
    if not settings.ltm_enabled or not user_id or not messages:
        return

    async def _run() -> None:
        try:
            conv = await repository.get_conversation(conversation_id)
            upto = getattr(conv, "ltm_extracted_upto_msg_id", None) or 0
            incremental = [
                m for m in messages
                if not isinstance(getattr(m, "id", None), int) or m.id > upto
            ]
            if not incremental:
                return
            stats = await extract_and_apply(user_id, conversation_id, incremental)
            new_upto = _max_msg_id(incremental)
            if new_upto > upto:
                await repository.update_ltm_extracted_upto(conversation_id, new_upto)
            logger.info(
                "ltm emergency snapshot done user=%s conv=%s upto %s->%s stats=%s",
                user_id, conversation_id, upto, new_upto, stats,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "ltm emergency snapshot failed user=%s conv=%s",
                user_id, conversation_id,
            )

    task = asyncio.create_task(_run())
    _emergency_tasks.add(task)
    task.add_done_callback(_emergency_tasks.discard)


async def retry_failed_episode_vectors(*, limit: int = 50) -> dict:
    """最终一致性补偿：把 Milvus 写入失败/待补嵌的情节重新向量化并回标 done。"""
    if not settings.ltm_enabled:
        return {"processed": 0, "succeeded": 0, "failed": 0}
    rows = await memory_repository.list_unvectorized_episodes(limit=limit)
    succeeded = 0
    failed = 0
    for row in rows:
        try:
            ts = int(row.created_at.timestamp()) if row.created_at else int(time.time())
            await long_term_memory_vector.upsert_episode(
                episode_id=row.id,
                user_id=row.user_id,
                conversation_id=row.conversation_id,
                episode_type=row.episode_type,
                summary=row.summary,
                created_ts=ts,
            )
            await memory_repository.mark_episode_vectorized(row.id, "done")
            succeeded += 1
        except Exception:
            logger.warning("ltm retry vector upsert failed episode_id=%s", row.id, exc_info=True)
            await memory_repository.mark_episode_vectorized(row.id, "failed")
            failed += 1
    return {"processed": len(rows), "succeeded": succeeded, "failed": failed}


async def shutdown() -> None:
    """应用关闭时取消未触发的防抖定时任务，避免悬挂任务告警。"""
    tasks = list(_debounce_tasks.values()) + list(_emergency_tasks)
    _debounce_tasks.clear()
    _emergency_tasks.clear()
    for t in tasks:
        if not t.done():
            t.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
