"""Agentic RAG 有界补检的缺口分析与补检查询生成（P0-1，循环 Spec §3.3）。

哲学与售前受限语义查询/selfcheck 一致:模型只填槽(action/focus/queries),
服务端做确定性校验(长度/控制字符/去重/截断),控制流(轮次上限/是否执行)全由图裁决。
模型异常/超时按 stop 处理(fail-safe):补检挂了最多回到今天的拒答,不产生新风险;
熔断开启沿用 selfcheck 同一约定,抛给 runtime 做整轮降级。
补检查询只进检索接口(参数化 Milvus),永不渲染给用户、不进 SQL/工具参数。
"""
import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.core import llm
from app.core.prompts import GAP_REWRITE_PROMPT
from app.gateway.circuit import raise_if_circuit_open

logger = logging.getLogger(__name__)

_MAX_QUERY_CHARS = 60
# 零宽/双向控制符:归一化去空白后仍可能残留,显式拒绝(防注入与不可见字符打转)
_ZERO_WIDTH = {"\u200b", "\u200c", "\u200d", "\u200e", "\u200f", "\u2060", "\ufeff"}


class _GapPlan(BaseModel):
    action: Literal["requery", "stop"] = Field(default="stop", description="模型只建议,是否执行由服务端裁决")
    focus: str = Field(default="", description="一句话缺口描述,留痕用")
    queries: list[str] = Field(default_factory=list, description="补检查询,服务端截断至上限")


def _norm_key(q: str) -> str:
    return "".join((q or "").split()).casefold()


def _has_control(s: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 or c in _ZERO_WIDTH for c in s)


def validate_gap_queries(queries: list[str], used_queries: list[str],
                         max_queries: int) -> list[str]:
    """确定性校验:非空、≤60 字、无控制字符、与历史归一化去重、截断至上限。
    全部重复/非法 → 返回空列表(调用方据此 stop,防打转)。纯函数,零模型调用,可单测。"""
    seen = {_norm_key(q) for q in (used_queries or []) if q}
    out: list[str] = []
    for raw in queries or []:
        clean = (raw or "").strip()
        if not clean or len(clean) > _MAX_QUERY_CHARS or _has_control(clean):
            continue
        key = _norm_key(clean)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(clean)
        if len(out) >= max_queries:
            break
    return out


def _stop(reason: str) -> dict:
    return {"action": "stop", "focus": "", "queries": [], "stop_reason": reason}


async def _call_model(inputs: dict) -> _GapPlan:
    """独立出来便于单测 monkeypatch;温度 0 保证可复现(沿用 query_understanding/selfcheck)。"""
    model = llm.structured(_GapPlan, temperature=0)
    return await (GAP_REWRITE_PROMPT | model).ainvoke(inputs)


async def plan_gap_queries(*, user_raw: str, seed_query: str,
                           evidence_snapshot: list[dict], selfcheck_reason: str,
                           signals: dict, used_queries: list[str],
                           round_no: int, max_queries: int) -> dict:
    """产出本轮补检查询。返回 {action, focus, queries, stop_reason}。
    action=stop 时 queries 恒空;任何模型异常 fail-safe 落 stop(熔断除外,抛给 runtime)。"""
    evidence = "\n".join(
        f"[{i+1}] {h.get('question', '')}: {h.get('answer', '')}"
        for i, h in enumerate(evidence_snapshot or [])
    ) or "(无证据)"
    inputs = {
        "user_raw": user_raw,
        "seed_query": seed_query,
        "round_no": round_no,
        "used_queries": "、".join(used_queries or []) or "(无)",
        "signals": json.dumps(signals or {}, ensure_ascii=False),
        "selfcheck_reason": selfcheck_reason or "(无,置信度闸判不足)",
        "evidence": evidence,
    }
    try:
        r = await _call_model(inputs)
    except Exception as exc:
        raise_if_circuit_open(exc)
        logger.warning("缺口分析失败,按 stop 落兜底 round=%s", round_no, exc_info=True)
        return _stop("gap_model_error")
    if r.action != "requery":
        return _stop("model_stop")
    queries = validate_gap_queries(list(r.queries or []), used_queries, max_queries)
    if not queries:
        return _stop("all_duplicate_or_invalid")
    return {"action": "requery", "focus": r.focus or "", "queries": queries,
            "stop_reason": ""}
