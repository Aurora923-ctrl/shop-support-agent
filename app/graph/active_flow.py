"""跨流程前台所有权：同一时刻只有一个流程在等待用户。

背景：工单、售前（含加购确认卡）、售后诊断各自有一套流程状态字段，过去"谁在等用户"
只能看各自状态，多个字段可能同时为等待态（如工单 awaiting_fields 尚未完成时用户转去
问导购，售前又进入 awaiting_preferences），状态规则只能按硬编码优先级裁决取消命令，
会把"结束当前澄清"误判成取消另一个流程。

契约：
- 流程节点进入等待态（需要用户补充/选择/确认）时，本模块在节点返回时把它登记为 active_flow；
- 流程走向执行/完成/取消/失败等非等待态时，若它仍是前台流程则清空 active_flow；
- 另一个流程进入等待态时直接接管前台（后进入者优先）；
- 入口 _graph_input 不重置 active_flow（跨轮保留）。
"""
from functools import wraps

from app.core import diagnosis_status as ds

FLOW_TICKET = "ticket"
FLOW_PRESALES = "presales"
FLOW_DIAGNOSIS = "diagnosis"

TICKET_WAITING = frozenset({"awaiting_fields", "awaiting_confirmation"})
PRESALES_WAITING = frozenset({"awaiting_preferences", "need_selection", "awaiting_confirmation"})
DIAGNOSIS_WAITING = ds.ACTIVE_STATUSES

_FLOWS = (
    (FLOW_TICKET, "ticket_flow_status", TICKET_WAITING),
    (FLOW_PRESALES, "presales_flow_status", PRESALES_WAITING),
    (FLOW_DIAGNOSIS, "diagnostic_flow_status", DIAGNOSIS_WAITING),
)


def derive_active_flow(previous: str, updates: dict) -> str:
    """根据一次节点返回里的流程状态变化，推导新的前台流程。"""
    active = previous or ""
    for flow, key, waiting in _FLOWS:
        status = updates.get(key)
        if status is None:
            continue
        if status in waiting:
            # 进入等待态：登记或接管前台（后进入者优先）
            active = flow
        elif active == flow:
            # 前台流程离开等待态：让位
            active = ""
    return active


def track_active_flow(fn):
    """节点包装器：在节点返回后统一维护 active_flow，节点本身无需逐处手写。"""
    @wraps(fn)
    async def wrapper(state, *args, **kwargs):
        out = await fn(state, *args, **kwargs)
        if not isinstance(out, dict):
            return out
        previous = state.get("active_flow") or ""
        derived = derive_active_flow(previous, out)
        return {**out, "active_flow": derived}

    wrapper._tracks_active_flow = True
    return wrapper