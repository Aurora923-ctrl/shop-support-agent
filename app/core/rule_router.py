"""Tiny exact-match fast paths. Rules recognize commands; they never authorize writes."""
import re

from app.core import diagnosis_status as ds

_HANDOFF = re.compile(r"^(?:转人工|转接人工|找人工客服|联系人工客服|我想转人工客服|我要转人工客服|我想转人工|我要转人工|请转人工|帮我转人工|我想找人工客服)[。！! ]*$")
_COMPLAINT = re.compile(r"^(?:我要投诉|我想投诉|投诉一下)[。！! ]*$")
_TICKET_CANCEL = re.compile(r"^(?:算了|不用了|不建了|取消|取消建单|先不建|不要建|别建了)[。！! ]*$")
_PRESALES_CANCEL = re.compile(r"^(?:算了|不用了|取消)[。！! ]*$")
_DIAGNOSIS_CANCEL = re.compile(r"^(?:算了|不用了|不修了|不查了|不退了|取消|取消诊断|先不查了|先不修了)[。！! ]*$")
_REFUND_STATUS = re.compile(r"^(?:查|查询|查看)(?:一下)?(?:我的)?退款(?:进度|状态)[？?。！! ]*$")
_REFUND_POLICY = re.compile(r"^(?:退款|退货)(?:政策|规则|条件|流程)是什么[？?。！! ]*$")


def foreground_flow(state: dict) -> str:
    """当前唯一前台流程（正在等待用户输入的流程），由 track_active_flow 统一维护。"""
    return str(state.get("active_flow") or "")


def match(text: str, state: dict) -> tuple[str, str] | None:
    value = re.sub(r"\s+", "", text or "")
    if not value:
        return None
    flow = foreground_flow(state)
    if (flow == "ticket" and state.get("ticket_flow_status") == "awaiting_fields"
            and _TICKET_CANCEL.fullmatch(value)):
        return "create_ticket", "ticket_cancel_command"
    if (flow == "presales" and state.get("presales_flow_status") == "awaiting_preferences"
            and _PRESALES_CANCEL.fullmatch(value)):
        return "product_recommendation", "presales_cancel_command"
    if (flow == "diagnosis" and state.get("diagnostic_flow_status") in ds.ACTIVE_STATUSES
            and _DIAGNOSIS_CANCEL.fullmatch(value)):
        return "repair_or_warranty", "diagnosis_cancel_command"
    if _REFUND_STATUS.fullmatch(value):
        return "refund_status_lookup", "exact_refund_status_query"
    if _REFUND_POLICY.fullmatch(value):
        return "policy_search", "exact_refund_policy_query"
    if _HANDOFF.fullmatch(value):
        return "transfer_human", "exact_handoff_command"
    if _COMPLAINT.fullmatch(value):
        return "complaint", "exact_complaint_command"
    return None


def is_ticket_cancel(text: str) -> bool:
    """A cancellation command is meaningful only inside the ticket subflow."""
    value = re.sub(r"\s+", "", text or "")
    return bool(_TICKET_CANCEL.fullmatch(value))


def is_diagnosis_cancel(text: str) -> bool:
    """取消诊断命令只在活跃诊断帧内生效（由路由/子图状态共同约束）。"""
    value = re.sub(r"\s+", "", text or "")
    return bool(_DIAGNOSIS_CANCEL.fullmatch(value))
