"""模块一评测基线：对当前固定 RAG 管道跑复杂问题（多跳/对比/全局/精确属性），
确定性量化「误拒率 / 属性混淆率 / 各场景证据召回与事实覆盖 / 检索延迟」。

默认零 LLM、可重复：
  - 检索直接复用线上一致的 hybrid_rerank（含子句拆分、RRF、rerank）；
  - 误拒判定复用线上置信度闸 compute_evidence_confidence 与 settings 阈值；
  - 证据召回、事实覆盖、混淆检查均为机械匹配，不依赖裁判模型。
跨会话记忆场景当前无记忆组件，本脚本据数据集给出失忆基线，待 P2 接入后用真实执行器重跑。

运行：make eval-baseline，或 PYTHONPATH=. uv run python -m evals.baseline.eval_baseline
产物：data/baseline/reports/baseline_report.txt（人读）/ baseline_report.json（程序读）
"""
import asyncio
import json
import pathlib
import time
from datetime import datetime

from app.config import settings
from app.core import retrieval
from app.core.confidence import compute_evidence_confidence
from app.gateway import shutdown as gateway_shutdown
from app.gateway import startup as gateway_startup

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DS = _ROOT / "evals/datasets/baseline/complex_questions.jsonl"
_MEM = _ROOT / "evals/datasets/baseline/memory_scenarios.json"
_OUT_DIR = _ROOT / "data/baseline/reports"
_OUT_JSON = _OUT_DIR / "baseline_report.json"
_OUT_TXT = _OUT_DIR / "baseline_report.txt"

K = settings.rerank_top_k
CATEGORY_LABEL = {
    "multi_hop": "多跳推理",
    "comparison": "对比聚合",
    "global": "全局遍历",
    "precise": "精确属性",
}
MEM_CAP_LABEL = {
    "information_extraction": "信息抽取",
    "multi_session_reasoning": "多会话推理",
    "temporal_reasoning": "时间推理",
    "knowledge_update": "知识更新",
    "abstention": "弃答",
}
# 已知知识库数据质量问题（人工核对，留待知识治理），随基线报告固化
DATA_QUALITY = [
    {
        "issue": "基础运费口径冲突",
        "detail": "开票与配送/运费与包邮写 6 元；商品与购物 FAQ/运费怎么算、会员运费权益两处写 10 元。",
        "impact": "精确属性题可能因命中不同 chunk 而给出冲突口径（见 PR11/PR12）。",
    }
]

_LINES: list[str] = []


def _log(msg=""):
    print(msg, flush=True)
    _LINES.append(msg)


def _norm(s: str) -> str:
    return "".join((s or "").split())


def _evidence_text(hits: list[dict]) -> str:
    return "\n".join(f"{h.get('question', '')} {h.get('answer', '')}" for h in hits)


def _section_recall(hits: list[dict], expect_sections: list[str]) -> float:
    if not expect_sections:
        return 1.0
    paths = " ".join((h.get("section_path", "") or "") for h in hits)
    hit_n = sum(1 for kw in expect_sections if kw and kw in paths)
    return hit_n / len(expect_sections)


def _point_coverage(hits: list[dict], points: list[str]) -> float:
    if not points:
        return 1.0
    ev = _norm(_evidence_text(hits))
    covered = sum(1 for p in points if _norm(p) in ev)
    return covered / len(points)


def _confusion_hits(hits: list[dict], forbidden: list[str]) -> list[str]:
    """Top-K 证据中出现的易混淆干扰事实（证据污染，潜在风险，不等同于答错）。"""
    ev = _norm(_evidence_text(hits))
    return [p for p in forbidden if _norm(p) in ev]


def _top1_text(hits: list[dict]) -> str:
    if not hits:
        return ""
    h = hits[0]
    return _norm(f"{h.get('question', '')} {h.get('answer', '')}")


def _top1_fact_coverage(hits: list[dict], points: list[str]) -> float:
    """Top1 单条最强证据覆盖期望事实的比例：衡量主证据本身能支撑多少正确答案。
    基于内容而非 section 名称，鲁棒于同一事实在多个 chunk 冗余（FAQ/专题/手册重复）。"""
    if not points:
        return 1.0
    t = _top1_text(hits)
    if not t:
        return 0.0
    return sum(1 for p in points if _norm(p) in t) / len(points)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


async def _evaluate_one(sample: dict) -> dict:
    q = sample["query"]
    t0 = time.perf_counter()
    # 与线上 retrieve_knowledge 一致：hybrid_rerank + 子句拆分（默认开启）
    hits = await retrieval.search_knowledge(q, strategy="hybrid_rerank", top_k=K)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    conf = compute_evidence_confidence(hits)
    will_refuse = conf.score < settings.evidence_confidence_threshold
    expect_sections = sample.get("expect_sections", [])
    expect_points = sample.get("expect_points", [])
    forbidden = sample.get("forbidden_points", [])
    sec_recall = _section_recall(hits, expect_sections)
    point_cov = _point_coverage(hits, expect_points)
    top1_cov = _top1_fact_coverage(hits, expect_points)
    distractors = _confusion_hits(hits, forbidden)  # Top-K 干扰（潜在污染，非答错）

    # 属性混淆（确定性代理）：Top1 主证据完全不支撑正确答案（方向错误/张冠李戴）。
    # 不在 Top1 检查 forbidden：汇总型 chunk 天然同时含正确值与其他场景值，会系统性误判。
    attr_confused = top1_cov <= 0.0
    # 通过口径：Top-K 事实全覆盖、Top1 主证据支撑正确答案、未被误拒
    passed = ((point_cov >= 1.0) and (top1_cov > 0.0) and (not will_refuse))
    return {
        "id": sample["id"],
        "category": sample["category"],
        "query": q,
        "section_recall": round(sec_recall, 3),
        "point_coverage": round(point_cov, 3),
        "confidence": conf.score,
        "will_refuse": will_refuse,
        "top1_fact_coverage": round(top1_cov, 3),
        "attr_confused": attr_confused,
        "distractors": distractors,
        "passed": passed,
        "latency_ms": round(latency_ms, 1),
        "top_sections": [h.get("section_path", "") for h in hits[:3]],
    }


def _aggregate(rows: list[dict]) -> dict:
    out = {}
    for cat in CATEGORY_LABEL:
        sub = [r for r in rows if r["category"] == cat]
        if not sub:
            continue
        n = len(sub)
        out[cat] = {
            "label": CATEGORY_LABEL[cat],
            "n": n,
            "section_recall": round(_mean([r["section_recall"] for r in sub]), 3),
            "point_coverage": round(_mean([r["point_coverage"] for r in sub]), 3),
            "top1_fact_coverage": round(_mean([r["top1_fact_coverage"] for r in sub]), 3),
            "refusal_rate": round(sum(1 for r in sub if r["will_refuse"]) / n, 3),
            "confusion_rate": round(sum(1 for r in sub if r["attr_confused"]) / n, 3),
            "distractor_rate": round(sum(1 for r in sub if r["distractors"]) / n, 3),
            "pass_rate": round(sum(1 for r in sub if r["passed"]) / n, 3),
            "avg_latency_ms": round(_mean([r["latency_ms"] for r in sub]), 1),
        }
    n = len(rows)
    out["overall"] = {
        "label": "总体",
        "n": n,
        "section_recall": round(_mean([r["section_recall"] for r in rows]), 3),
        "point_coverage": round(_mean([r["point_coverage"] for r in rows]), 3),
        "top1_fact_coverage": round(_mean([r["top1_fact_coverage"] for r in rows]), 3),
        "refusal_rate": round(sum(1 for r in rows if r["will_refuse"]) / n, 3),
        "confusion_rate": round(sum(1 for r in rows if r["attr_confused"]) / n, 3),
        "distractor_rate": round(sum(1 for r in rows if r["distractors"]) / n, 3),
        "pass_rate": round(sum(1 for r in rows if r["passed"]) / n, 3),
        "avg_latency_ms": round(_mean([r["latency_ms"] for r in rows]), 1),
    }
    return out


def _print_table(agg: dict):
    keys = list(CATEGORY_LABEL.keys()) + ["overall"]
    header = f"{'场景':<8}{'题数':>4}{'证据召回':>9}{'事实覆盖':>9}{'Top1覆盖':>9}{'误拒率':>8}{'混淆率':>8}{'通过率':>8}{'均延迟':>8}"
    _log(header)
    _log("-" * len(header))
    for k in keys:
        if k not in agg:
            continue
        a = agg[k]
        _log(f"{a['label']:<8}{a['n']:>4}{a['section_recall']:>9.2f}{a['point_coverage']:>9.2f}"
             f"{a['top1_fact_coverage']:>9.2f}{a['refusal_rate']:>8.2f}{a['confusion_rate']:>8.2f}"
             f"{a['pass_rate']:>8.2f}{a['avg_latency_ms']:>8.0f}")


def _memory_baseline() -> dict:
    """当前无长期记忆组件：需要历史信息的问题在无记忆状态下无法作答，给出失忆基线。"""
    mem = json.loads(_MEM.read_text(encoding="utf-8"))
    qs = mem["questions"]
    per_cap = {}
    for cap, label in MEM_CAP_LABEL.items():
        sub = [q for q in qs if q["capability"] == cap]
        if not sub:
            continue
        # 非弃答类：无记忆 → 无法获取历史事实，基线通过率 0；
        # 弃答类：理想是弃答，但当前无记忆组件也无专门弃答策略，记为待 P2 验证，不冒充通过。
        per_cap[cap] = {"label": label, "n": len(sub),
                        "baseline_pass_rate": 0.0, "status": "无记忆组件，待 P2 接入重跑"}
    return {"user_id": mem["user_id"], "sessions": len(mem["sessions"]),
            "questions": len(qs), "by_capability": per_cap}


async def main() -> int:
    await gateway_startup()  # 独立脚本不走 FastAPI lifespan，手动初始化网关（嵌入/重排 httpx 单例）
    try:
        return await _run()
    finally:
        await gateway_shutdown()


async def _run() -> int:
    samples = [json.loads(ln) for ln in _DS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    _log(f"=== 模块一评测基线 · {datetime.now():%Y-%m-%d %H:%M} ===")
    _log(f"复杂问题集 {len(samples)} 题，检索策略 hybrid_rerank，top_k={K}，"
         f"置信度阈值={settings.evidence_confidence_threshold}")
    _log("（默认确定性模式：零 LLM，误拒按线上置信度闸判定）\n")

    rows = await asyncio.gather(*(_evaluate_one(s) for s in samples))
    rows = list(rows)
    agg = _aggregate(rows)

    _log("--- 复杂问题基线（当前固定 RAG 管道）---")
    _print_table(agg)

    # 个案点名，便于追溯
    refused = [r["id"] for r in rows if r["will_refuse"]]
    top1_miss = [r["id"] for r in rows if r["attr_confused"]]
    polluted = [f"{r['id']}({'/'.join(r['distractors'])})" for r in rows if r["distractors"]]
    _log("\n-- 被置信度闸误拒个案：" + ("、".join(refused) if refused else "0 例") + " --")
    _log("-- Top1 主证据来源错误（属性混淆）：" + ("、".join(top1_miss) if top1_miss else "0 例") + " --")
    _log("-- Top-K 含干扰证据（潜在污染，非答错）：" + ("、".join(polluted) if polluted else "0 例") + " --")

    _log("\n--- 跨会话记忆基线（当前无长期记忆）---")
    mem_base = _memory_baseline()
    for cap, a in mem_base["by_capability"].items():
        _log(f"{a['label']:<8} n={a['n']:<2} 基线通过率={a['baseline_pass_rate']:.2f}（{a['status']}）")

    _log("\n--- 成本与延迟口径 ---")
    _log(f"平均检索延迟 {agg['overall']['avg_latency_ms']:.0f}ms；本模式生成 LLM 调用 0 次、无生成 token 成本。")
    _log("端到端单轮成本（含生成 LLM）与生成延迟：通过 make eval-l2 在 Langfuse 真实实验获取。")

    _log("\n--- 已知数据质量问题 ---")
    for d in DATA_QUALITY:
        _log(f"· {d['issue']}：{d['detail']} 影响：{d['impact']}")

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "strategy": "hybrid_rerank",
        "top_k": K,
        "evidence_confidence_threshold": settings.evidence_confidence_threshold,
        "chat_model": settings.chat_model,
        "mode": "deterministic_zero_llm",
        "n_complex_questions": len(samples),
        "avg_retrieval_latency_ms": agg["overall"]["avg_latency_ms"],
        "generation_llm_calls": 0,
        "cost_note": "确定性基线零生成LLM调用、不产生生成token成本（检索段含嵌入/重排）；端到端单轮成本与生成延迟见 eval-l2 Langfuse 真实实验。",
    }
    report = {"meta": meta, "aggregate": agg, "cases": rows,
              "memory_baseline": mem_base, "data_quality": DATA_QUALITY}

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _OUT_TXT.write_text("\n".join(_LINES) + "\n", encoding="utf-8")
    _OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                         encoding="utf-8")
    _log(f"\n已生成：{_OUT_JSON.relative_to(_ROOT)} · {_OUT_TXT.relative_to(_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
