"""售前推荐来源校验（Provenance Gate）。

推荐文本里出现的商品号、价格、规格必须逐字来自本轮候选事实，否则这句话是模型编的。
这类校验机械可判、不需要再调 LLM，思想与 core/model_guard（型号封闭集合）一致，
但把校验对象从"型号"通用化为"商品号 / 价格 / 规格"。

只做校验与重写提示，不替模型猜正确值；空候选/空集合时对应维度保守跳过，避免误报。
"""
from collections.abc import Mapping
import re

_PRODUCT_ID_RE = re.compile(r"P\d{2,}")
_PRICE_RE = re.compile(r"¥\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*元")
_SPEC_RE = re.compile(r"(标准装|家庭装|试用装)")


def validate_recommendation(text: str, candidates: list[dict]) -> list[str]:
    """Validate rendered/user-facing text, binding nearby facts to a product ID.

    The generation path uses validate_plan before rendering. This text-level
    helper remains for evaluation and catches cross-product fact swaps.
    """
    by_id = {str(c.get("product_id")): c for c in candidates or []
             if c.get("product_id")}
    ids = list(_PRODUCT_ID_RE.finditer(text or ""))
    violations: list[str] = []
    for index, match in enumerate(ids):
        pid = match.group(0)
        product = by_id.get(pid)
        if product is None:
            violations.append(f"商品号 {pid} 不在本轮候选集合内")
            continue
        end = ids[index + 1].start() if index + 1 < len(ids) else len(text)
        segment = (text or "")[match.end():end]
        prices = [round(float(m.group(1) or m.group(2)), 2)
                  for m in _PRICE_RE.finditer(segment)]
        expected_price = round(float(product.get("price", 0)), 2)
        if any(price != expected_price for price in prices):
            violations.append(f"商品 {pid} 的价格与商品记录不符")
        specs = _SPEC_RE.findall(segment)
        expected_spec = product.get("spec")
        if any(spec != expected_spec for spec in specs):
            violations.append(f"商品 {pid} 的规格与商品记录不符")

    # Facts without a nearby product ID remain checked against the candidate
    # pool for legacy comparison prose and evaluation reports.
    all_prices = {round(float(c["price"]), 2) for c in candidates or []
                  if c.get("price") is not None}
    all_specs = {c["spec"] for c in candidates or [] if c.get("spec")}
    for m in _PRICE_RE.finditer(text or ""):
        price = round(float(m.group(1) or m.group(2)), 2)
        if price not in all_prices:
            violations.append(f"价格 {m.group(0).strip()} 不在候选价格集合内")
    for spec in _SPEC_RE.findall(text or ""):
        if spec not in all_specs:
            violations.append(f"规格 {spec} 不在候选规格集合内")
    return list(dict.fromkeys(violations))

def validate_plan(plan, candidates: list[dict], *,
                  requested_spec: str | None = None,
                  kb_evidence_by_id: Mapping[str, Mapping] | None = None) -> list[str]:
    """Validate structured selections, bound KB evidence IDs, and targeted advice text.

    Prices/specs are not accepted from the model at all; the caller renders them
    from the selected candidate after this check.
    """
    choices = (plan.get("recommendations", []) if isinstance(plan, Mapping)
               else getattr(plan, "recommendations", []))
    by_id = {str(c.get("product_id")): c for c in candidates or []
             if c.get("product_id")}
    violations: list[str] = []
    if not choices:
        return ["推荐结果为空"]

    prices = [float(c.get("price", 0)) for c in by_id.values()]
    warranties = [float(c.get("warranty_months", 0)) for c in by_id.values()]
    top_id = str((candidates or [{}])[0].get("product_id") or "")
    seen_ids: set[str] = set()
    ev_map = kb_evidence_by_id or {}

    for choice in choices:
        get = choice.get if isinstance(choice, Mapping) else lambda k, d=None: getattr(choice, k, d)
        pid = str(get("product_id", ""))
        if pid in seen_ids:
            violations.append(f"商品 {pid} 被重复推荐")
        seen_ids.add(pid)
        product = by_id.get(pid)
        if product is None:
            violations.append(f"商品号 {pid or '(空)'} 不在本轮候选集合内")
            continue
        reason_codes = get("reason_codes", []) or []
        if len(reason_codes) != len(set(reason_codes)):
            violations.append(f"商品 {pid} 的理由代码重复")
        price = float(product.get("price", 0))
        warranty = float(product.get("warranty_months", 0))
        for code in reason_codes:
            valid = (
                (code == "top_ranked" and pid == top_id)
                or (code == "lowest_price" and price == min(prices))
                or (code == "longest_warranty" and warranty > 0
                    and warranty == max(warranties))
                or (code == "matches_requested_spec" and bool(requested_spec)
                    and product.get("spec") == requested_spec)
            )
            if not valid:
                violations.append(f"商品 {pid} 的理由 {code} 与候选事实或用户条件不符")

        evidence_ids = get("evidence_ids", []) or []
        if len(evidence_ids) != len(set(evidence_ids)):
            violations.append(f"商品 {pid} 的知识证据编号重复")
        for eid in evidence_ids:
            entry = ev_map.get(str(eid))
            if entry is None:
                violations.append(f"商品 {pid} 引用了不存在的知识证据 {eid}")
            elif str(entry.get("product_id") or "") != pid:
                violations.append(f"商品 {pid} 引用了属于其他商品的知识证据 {eid}")

        advice = str(get("targeted_advice", "") or "").strip()
        if advice:
            text_violations = validate_recommendation(advice, [product])
            for tv in text_violations:
                violations.append(f"商品 {pid} 的推荐语事实违规：{tv}")
    return violations


def repair_hint(violations: list[str]) -> str:
    """重写提示：只指出无依据项，不替模型猜正确事实。"""
    return (
        "上一版选择存在以下问题：" + "；".join(violations)
        + "。请重新选择本轮候选中的商品，并只使用成立的理由代码；商品价格、"
        "规格等事实由系统展示，不要生成任何商品事实。拿不准时改选候选中的其他商品。"
    )
