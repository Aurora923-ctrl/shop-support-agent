"""售后排障步骤手册：从 data/kb/after-sales-manual.md 的“常见故障自查”确定性解析。

KB 是事实源，代码不另抄一份步骤文本；配 tests/core/test_entitlement_policy.py 的
同步测试，防止文案改了代码/常量没跟上。
"""
from __future__ import annotations

from pathlib import Path

KB_PATH = Path(__file__).resolve().parents[2] / "data" / "kb" / "after-sales-manual.md"
SOURCE_REF = "after-sales-manual.md#常见故障自查"
DEVICE_KEYWORDS = ("猫砂盆", "饮水机", "喂食器", "摄像头")


def _parse_steps(text: str) -> list[dict]:
    steps: list[dict] = []
    in_section = False
    index = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            in_section = line.lstrip("# ").strip() == "常见故障自查"
            continue
        if not in_section or not line.startswith("- "):
            continue
        body = line[2:].strip()
        for sep in (":", "："):
            if sep in body:
                title, detail = body.split(sep, 1)
                break
        else:
            title, detail = body, ""
        title, detail = title.strip(), detail.strip()
        if not title or not detail:
            continue
        index += 1
        device = next((kw for kw in DEVICE_KEYWORDS if kw in title), "")
        steps.append({
            "step_id": f"troubleshoot_{index}",
            "device_key": device,
            "title": title,
            "text": detail,
            "source_ref": SOURCE_REF,
        })
    return steps


def _load_steps() -> list[dict]:
    try:
        return _parse_steps(KB_PATH.read_text(encoding="utf-8"))
    except OSError:
        return []


STEPS: list[dict] = _load_steps()


def all_steps() -> list[dict]:
    return [dict(step) for step in STEPS]


def lookup_steps(product_name: str, text: str = "") -> list[dict]:
    """按商品名匹配设备关键词；匹配不到再按用户原话匹配；都没有返回空列表。"""
    product = product_name or ""
    for keyword in DEVICE_KEYWORDS:
        if keyword in product:
            return [dict(s) for s in STEPS if s["device_key"] == keyword]
    raw = text or ""
    for keyword in DEVICE_KEYWORDS:
        if keyword in raw:
            return [dict(s) for s in STEPS if s["device_key"] == keyword]
    return []


def step_map(steps: list[dict] | None = None) -> dict[str, dict]:
    return {step["step_id"]: step for step in (STEPS if steps is None else steps)}