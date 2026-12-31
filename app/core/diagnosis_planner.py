"""售后联合诊断的模型侧：有界只读取证 + 单次结构化决策 + 确定性兜底。"""
from __future__ import annotations

import json
import logging
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from app.config import settings
from app.core import llm
from app.core.prompts import DIAGNOSIS_DECISION_PROMPT, DIAGNOSIS_TOOL_SYSTEM
from app.tools import engine, registry

logger = logging.getLogger(__name__)

# 只读取证白名单：诊断子图物理上不绑定写工具（create_ticket 等走 suggested_actions 交回确定性流）。
READ_ONLY_TOOL_NAMES = ("query_logistics", "query_warranty", "query_faq")

_NOT_OPENED_RE = re.compile(r"(?:未|没|没有|还没|尚未)(?:拆封|拆开|打开|使用|用过)")
_OPENED_RE = re.compile(r"(?:已拆封|拆封了|拆开了|拆过包装|已经拆|已使用|已经用了|用过了|使用过了|用了[一二两三四五六七八九十\d]+[天周月])")


def extract_user_facts(text: str) -> dict:
    """确定性抽取用户明确陈述的物理世界事实（如是否已拆封/使用），只收紧不放开。"""
    raw = (text or "").strip()
    if not raw or _NOT_OPENED_RE.search(raw):
        return {}
    if _OPENED_RE.search(raw):
        return {"opened": True}
    return {}


class DiagnosisDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feedback: Literal["initial", "tried_failed", "resolved", "other"] = "initial"
    symptom_summary: str = Field(default="", max_length=200)
    chosen_step_ids: list[str] = Field(default_factory=list, max_length=3)
    proposed_action: Literal["none", "create_ticket", "quality_refund_form", "transfer_human"] = "none"
    ask_user: str = Field(default="", max_length=200)
    reply_text: str = Field(default="", max_length=400)
    opened: bool | None = None


def _resolve_feedback(raw: str) -> str:
    text = (raw or "").strip()
    if any(word in text for word in ("好了", "恢复了", "恢复正常", "正常了", "解决了", "可以了")):
        return "resolved"
    if any(word in text for word in ("没用", "还是不行", "仍不行", "依旧", "还是报错",
                                     "没反应", "不行", "没解决")):
        return "tried_failed"
    return "initial"


def fallback_decision(user_text: str, *, allowed_actions: list[str] | None = None) -> DiagnosisDecision:
    """模型不可用时的安全默认值：不选步骤、不承诺任何动作、只保留确定性反馈分类。"""
    return DiagnosisDecision(feedback=_resolve_feedback(user_text), chosen_step_ids=[],
                            proposed_action="none", ask_user="", reply_text="")


async def gather_evidence(*, user_text: str, case: dict, snapshot: dict, steps: list[dict],
                          conversation_id: int, user_id: str,
                          max_steps: int | None = None) -> list[str]:
    """有界 ReAct：只绑定只读白名单工具，最多 max_steps 步，收集证据摘要。

    任何异常都降级返回已收集的记录（诊断仍可依据确定性 facts 与 playbook 继续）。
    """
    budget = settings.diagnosis_max_tool_steps if max_steps is None else max_steps
    if budget <= 0:
        return []
    notes: list[str] = []
    try:
        all_specs = await registry.get_all_specs()
    except Exception:  # noqa: BLE001 —— MCP 不可达不能阻断诊断
        logger.warning("诊断取证：工具目录不可用，跳过工具取证", exc_info=True)
        return notes
    specs = {spec.name: spec for spec in all_specs
             if spec.name in READ_ONLY_TOOL_NAMES and spec.permission == "read"}
    if not specs:
        return notes
    context = {
        "case": {key: case.get(key) for key in ("order_id", "product_name", "stage")},
        "entitlement_snapshot": snapshot,
        "playbook_steps": steps,
    }
    messages = [
        SystemMessage(content=DIAGNOSIS_TOOL_SYSTEM),
        HumanMessage(content=(f"已锁定事实：{json.dumps(context, ensure_ascii=False)}\n\n"
                              f"用户本轮原话：{user_text}")),
    ]
    try:
        model = llm.get_chat_model(streaming=False).bind_tools([s.tool for s in specs.values()])
    except Exception:  # noqa: BLE001
        logger.warning("诊断取证：模型绑定工具失败，跳过工具取证", exc_info=True)
        return notes
    steps_used = 0
    while steps_used < budget:
        try:
            ai = await model.ainvoke(messages)
        except Exception:  # noqa: BLE001
            logger.warning("诊断取证：模型调用失败，降级为已收集证据", exc_info=True)
            break
        tool_calls = getattr(ai, "tool_calls", None) or []
        if not tool_calls:
            break
        messages.append(ai)
        steps_used += 1
        for tc in tool_calls:
            run = await engine.execute_tool_call(tc, conversation_id, specs, user_id=user_id)
            messages.append(run.tool_message)
            content = getattr(run.tool_message, "content", "") or ""
            notes.append(f"[{tc.get('name', '')}] {content[:300]}")
    return notes[:6]


async def decide(*, user_text: str, case: dict, snapshot: dict, steps: list[dict],
                 allowed_actions: list[str], evidence_notes: list[str]) -> DiagnosisDecision:
    model = llm.structured(DiagnosisDecision, model=llm.resolve_slot("intent")[0],
                           slot="intent", temperature=0)
    payload = {
        "order_summary": {
            "order_id": case.get("order_id"),
            "product_name": case.get("product_name"),
            "delivered_at": case.get("delivered_at"),
            "symptom_summary": case.get("symptoms") or [],
            "step_attempts": case.get("step_attempts") or [],
        },
        "entitlement_snapshot": snapshot,
        "available_steps": steps,
        "allowed_actions": allowed_actions,
        "evidence_notes": evidence_notes,
        "user_text": user_text,
    }
    return await (DIAGNOSIS_DECISION_PROMPT | model).ainvoke(
        {"payload": json.dumps(payload, ensure_ascii=False)})