"""Pure helpers for the deterministic ticket workflow."""
import re


_ACTION_CLAUSE = re.compile(
    r"(?:请|麻烦|帮我|给我)?(?:分别)?"
    r"(?:建|创建|新建|开|提交|生成|登记|记录)"
    r"(?:一张|一个|两个|几张|下|一下|个)?"
    r"(?:售后|投诉|咨询)?(?:问题|事项|反馈)?(?:工单|客服记录)"
    r"(?:跟进|处理)?"
)
_GENERIC_ACTION = re.compile(
    r"(?:请|麻烦|帮我|给我)?(?:分别)?"
    r"(?:登记|提交)(?:一下)?(?:售后|投诉)(?:问题|事项|反馈)?"
)
_AFTERSALES = re.compile(
    r"售后|损坏|坏了|坏掉|漏电|故障|失灵|不能用|无法使用|质量问题|"
    r"破损|维修|保修|换新|开裂|异响|不工作"
)
_COMPLAINT = re.compile(
    r"投诉|态度|服务差|服务不好|欺骗|误导|追责|不满|商家问题|客服问题"
)
_CONSULT = re.compile(r"咨询|建议|记录一下|反馈一下")
_SEPARATE_TICKET_REQUEST = re.compile(
    r"分别(?:建|创建|登记|提交|开)|各(?:自)?(?:建|创建|登记|提交|开)|"
    r"(?:两个|多张|几张)工单|每个问题.*工单"
)
_LEADING_NOISE = re.compile(r"^(?:我的|这个|那个|关于|问题是|情况是)+")
_TRAILING_NOISE = re.compile(r"(?:这个问题|该问题|的问题|跟进处理|请处理|麻烦处理)$")
def infer_ticket_type(text: str, *, fallback: bool = True) -> str | None:
    normalized = re.sub(r"\s+", "", text or "")
    if _COMPLAINT.search(normalized):
        return "投诉"
    if _AFTERSALES.search(normalized):
        return "售后"
    if _CONSULT.search(normalized):
        return "咨询"
    return "咨询" if fallback and normalized else None


def _clean_issue(text: str) -> str:
    value = _ACTION_CLAUSE.sub("", text or "")
    value = _GENERIC_ACTION.sub("", value)
    value = value.strip(" ，,。；;：:！？!?\t\r\n")
    value = _LEADING_NOISE.sub("", value)
    value = _TRAILING_NOISE.sub("", value)
    return value.strip(" ，,。；;：:！？!?\t\r\n")


def build_ticket_drafts(text: str) -> list[dict]:
    """Build one draft per request; conjunctions may describe one issue."""
    global_type = infer_ticket_type(text, fallback=False)
    cleaned = _clean_issue(text)
    return [{
        "description": cleaned,
        "ticket_type": infer_ticket_type(
            cleaned, fallback=False) or global_type or "咨询",
    }]


def requests_separate_tickets(text: str) -> bool:
    """Detect an explicit multi-ticket request; conjunctions alone are ambiguous."""
    return bool(_SEPARATE_TICKET_REQUEST.search(re.sub(r"\s+", "", text or "")))


def missing_fields(draft: dict) -> list[str]:
    missing = []
    if not str(draft.get("description") or "").strip():
        missing.append("description")
    if draft.get("ticket_type") not in {"售后", "投诉", "咨询"}:
        missing.append("ticket_type")
    return missing
