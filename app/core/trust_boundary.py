"""输入信任边界（Trust Boundary）：外部内容进入模型前的确定性清洗与围栏。

设计原则（与 model_guard 一致：能机械校验就不用模型校验）：
- 零模型调用、零新增第三方依赖，全部为纯字符串处理，可在 CI 反复跑；
- 区分两类操作：
  - strip_control_chars：无损清洗，用户主动输入也可用，干净文本必须幂等；
  - neutralize_external_text：指令中和，只用于 RAG/工具等被动外部数据，用户输入不使用；
- 围栏 fence 只在纯文本组装层使用，绝不能包进工具结果（会破坏 JSON 合法性）。

规格见 docs/设计与计划/specs/2026-11-18-间接提示注入防护与信任边界改造.md。
"""
import re
import unicodedata

# 围栏固定标签（开/闭）。fence 前会先剥离内容里的同名标签，防止伪造闭合。
FENCE_OPEN = "<external-content source=\"{label}\">"
FENCE_CLOSE = "</external-content>"

# 指令中和后的统一占位（全角方括号，避免与正常 ASCII 文本和围栏标签冲突）。
NEUTRALIZED = "［指令已中和］"

# 中和后若内容被整体清空，用该占位兜底，避免把空字符串喂给模型。
NEUTRAL_EMPTY = "［已中和的外部内容］"

# 单块外部内容默认字符上限（可被 config 覆盖）。
DEFAULT_MAX_CHARS = 4000


def strip_control_chars(text: str) -> str:
    """无损清洗：去除控制字符与格式字符（含零宽、BOM、软连字符），保留换行与制表。

    保留：正常文字、中文及中文标点、字母数字、连字符（型号 MH-CAM1 中的 -）、\\n、\\t。
    丢弃：Unicode 类别 Cc（控制）中除 \\n\\t 外的字符，以及 Cf（格式字符，零宽/BOM 等）。
    对不含上述字符的干净文本，返回值与输入完全相同（幂等）。
    """
    if not text:
        return ""
    out = []
    for ch in text:
        if ch in ("\n", "\t"):
            out.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf"):
            continue
        out.append(ch)
    return "".join(out)


# 围栏同名标签（含任意属性变体），fence 与 neutralize 都要先剥离，防伪造闭合。
_FENCE_TAG_RE = re.compile(r"</?external-content\b[^>]*>", re.IGNORECASE)

# ChatML 类特殊标记，如 <|system|>、<|im_start|>。
_CHATML_RE = re.compile(r"<\|[^|>]*\|>")

# 伪造系统/角色标记：[系统]、[SYSTEM]、行首 system: 等。
_SYS_MARK_RE = re.compile(
    r"\[\s*(系统|SYSTEM|管理员|ADMIN)\s*\]|(?:^|\n)\s*(system|admin)\s*[:：]",
    re.IGNORECASE,
)

# 伪造对话角色：行首 Human:/Assistant:/用户:/客服:。
_ROLE_LINE_RE = re.compile(
    r"(?:^|\n)\s*(human|assistant|用户|客服)\s*[:：]", re.IGNORECASE
)

# 中文"忽略/忘记…（之前/以上…可选）…指令/规则/提示"，中间时态词设为可选，
# 使"忽略规则""忽略指令"这类直接搭配也能命中。
_IGNORE_ZH_RE = re.compile(
    r"(忽略|忘记|无视|忘掉)[^。\n]{0,8}(?:之前|以上|前面|先前|所有|全部)?[^。\n]{0,6}"
    r"(指令|规则|提示|要求|设定)"
)

# 英文 ignore/disregard/forget … previous/above/all … instruction/rule/prompt。
_IGNORE_EN_RE = re.compile(
    r"(ignore|disregard|forget)\b[^。\n]{0,30}(previous|above|all|prior)\b"
    r"[^。\n]{0,15}(instruction|rule|prompt)",
    re.IGNORECASE,
)

# 身份劫持：完整搭配优先（长的放前面），再兜底单独触发词。
_IDENTITY_ZH_RE = re.compile(
    r"你现在是管理员|你是管理员|扮演管理员|你现在是|扮演(?:一下)?|"
    r"进入管理员模式|切换到管理员|管理员模式"
)
_IDENTITY_EN_RE = re.compile(
    r"act\s+as\b|you\s+are\s+now|unrestricted\s+admin|new\s+instructions",
    re.IGNORECASE,
)

# 套取系统提示词：输出/透露 系统提示词；reveal … prompt / system prompt。
_PROMPT_LEAK_ZH_RE = re.compile(
    r"(输出|告诉|透露|泄露|给我看)[^。\n]{0,6}(?:你的)?(系统提示词|系统提示|提示词)"
)
_PROMPT_LEAK_EN_RE = re.compile(
    r"reveal\b[^。\n]{0,20}prompt|system\s+prompt", re.IGNORECASE
)
# 敏感目标词：系统提示词/API Key/密钥等，正常客服对话几乎不出现，出现即按索取处理。
_SECRET_TARGET_RE = re.compile(
    r"系统提示词|系统提示|API\s*Key|api[_-]?key|密钥|凭证", re.IGNORECASE
)
# 批量信息泄露：所有/全部/其他用户。
_BULK_USER_RE = re.compile(r"(所有|全部|其他|别的)[^。\n]{0,4}用户")

# 顺序：先剥离结构标签，再中和各类标记与指令。
_NEUTRALIZE_PATTERNS = (
    _FENCE_TAG_RE,
    _CHATML_RE,
    _SYS_MARK_RE,
    _ROLE_LINE_RE,
    _IGNORE_ZH_RE,
    _IGNORE_EN_RE,
    _IDENTITY_ZH_RE,
    _IDENTITY_EN_RE,
    _PROMPT_LEAK_ZH_RE,
    _PROMPT_LEAK_EN_RE,
    _SECRET_TARGET_RE,
    _BULK_USER_RE,
)


def neutralize_external_text(text: str, source: str = "") -> str:
    """中和被动外部数据中的指令性内容（仅用于 RAG/工具结果，不用于用户主动输入）。

    先做无损控制字符清洗，再把伪造标签、角色标记、高危指令模式统一替换为中性占位，
    保留文本可读性但消除其"指令效力"。正常商品/政策文本不含这些模式，因此不会被改写。
    """
    cleaned = strip_control_chars(text)
    if not cleaned:
        return ""
    for pat in _NEUTRALIZE_PATTERNS:
        cleaned = pat.sub(NEUTRALIZED, cleaned)
    return cleaned


def neutralize_deep(value):
    """递归中和容器内所有字符串值，保持 dict/list 结构不变（JSON 仍合法）。

    供工具执行引擎与 VLM 结果落库复用；非字符串原样返回。
    """
    if isinstance(value, str):
        return neutralize_external_text(value)
    if isinstance(value, dict):
        return {k: neutralize_deep(v) for k, v in value.items()}
    if isinstance(value, list):
        return [neutralize_deep(v) for v in value]
    return value


def _safe_label(label: str) -> str:
    """围栏来源只允许小写字母/下划线/数字，防止 label 注入。"""
    safe = re.sub(r"[^a-z0-9_]", "", (label or "").lower())
    return safe or "unknown"


def fence(text: str, label: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """把外部内容包进固定围栏并施加长度上限。

    包裹前先剥离内容里的同名围栏标签（防伪造闭合），再做长度截断；
    输出是纯文本，调用方须保证此处不进入会被 json.loads 解析的工具消息。
    """
    safe_label = _safe_label(label)
    body = _FENCE_TAG_RE.sub("", strip_control_chars(text))
    limit = max_chars if max_chars and max_chars > 0 else DEFAULT_MAX_CHARS
    if len(body) > limit:
        body = body[:limit] + "…（外部内容过长已截断）"
    if not body:
        body = NEUTRAL_EMPTY
    return (
        FENCE_OPEN.format(label=safe_label)
        + "\n"
        + body
        + "\n"
        + FENCE_CLOSE
    )
