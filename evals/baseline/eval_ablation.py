"""G3 四臂 2x2 归因评测（T / L / G / B，附 T_cal 参考列）：循环与图谱收益分开归因。

协议权威：协同规格 §9 阶段 3.1、GraphRAG 规格 §8.3（G3 门）。

臂定义（同轮同上游顺序执行，逐题配对归因）：
  T     = 零 LLM 单轮 hybrid_rerank + 线上置信度闸（复用 eval_agentic._t_one）；
  T_cal = 与 T 同一批命中，阈值换 G0 冻结校准值 0.25（参考列，零额外调用）；
  L     = 真实执行器 循环on 图谱off（装图谱前的知识路真实行为）；
  G     = 真实执行器 循环off 图谱on（图谱首轮证据、无补检循环）；
  B     = 真实执行器 循环on 图谱on（当前生产配置）。
同轮干净归因对：L->B = 图谱净效应（循环on）；G->B = 循环净效应（图谱on）。
  跨轮参考：G1 冻结 L0->L = 循环净效应（图谱off）；T->L 含 understand/selfcheck 层，
  只披露不单独归因（T 是零 LLM 代理锚点，不是真实线上基线）。
交互指标：B 臂图谱命中 ok 子集上循环触发率应低于 L 臂（全局仅参考）。
perf 同口径：guard-simple_faq 桶 P95 四臂对比（与 G2 GR5 同口径）。

口径披露：知识路组件级基准（bypass 上游 classify_intent）；生产归属由
  eval_routing + eval_presales_text_to_sql 分别覆盖线上路由和售前 Text-to-SQL 查询契约；
  图谱消融本身只衡量知识路，不再把售前图谱评测作为前提。

运行：.venv python -m evals.baseline.eval_ablation
冒烟：python -m evals.baseline.eval_ablation --ids MH01,ST-FI060,GS01 --smoke
产物：data/baseline/reports/ablation_report.{txt,json}（--smoke 时 *_smoke.*）
"""
import argparse
import asyncio
import hashlib
import json
import pathlib
from datetime import datetime

from app.config import settings
from app.gateway import shutdown as gateway_shutdown
from app.gateway import startup as gateway_startup
from evals.baseline import eval_agentic as ea
from evals.baseline import eval_graph as eg

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DS_DIR = _ROOT / "evals/datasets/baseline"
_OUT_DIR = _ROOT / "data/baseline/reports"
_log = ea._log


async def _run_real_arm(samples: list[dict], agentic: bool, graph: bool,
                        concurrency: int, tag: str) -> list[dict]:
    """真实模型臂：只切两个引擎开关，执行器与线上图同语义（ea._l_one）。"""
    old_a = settings.agentic_rag_enabled
    old_g = settings.graph_rag_enabled
    old_s = settings.graph_rag_shadow_mode
    settings.agentic_rag_enabled = agentic
    settings.graph_rag_enabled = graph
    settings.graph_rag_shadow_mode = False
    eg._reset_graph_capture()
    rows: list[dict] = []
    try:
        sem = asyncio.Semaphore(concurrency)
        done = 0
        tasks = [asyncio.create_task(ea._l_one(s, sem)) for s in samples]
        for fut in asyncio.as_completed(tasks):
            rows.append(await fut)
            done += 1
            if done % 20 == 0 or done == len(samples):
                _log(f"[{tag}] {done}/{len(samples)} 完成")
    finally:
        settings.agentic_rag_enabled = old_a
        settings.graph_rag_enabled = old_g
        settings.graph_rag_shadow_mode = old_s
    order = {s["id"]: i for i, s in enumerate(samples)}
    rows.sort(key=lambda r: order[r["id"]])
    for r in rows:
        r["graph_rec"] = eg._GRAPH_REC.get(r["query"])
        r["graph_final"] = eg._GRAPH_FINAL.get(r["query"])
    return rows


def _fault(r: dict) -> bool:
    return bool(r.get("final_selfcheck_fault") or r.get("round0_selfcheck_fault")
                or r.get("error"))


def _paired(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """逐题配对净效应：全量 + 剔除上游故障两口径，修复/回归分开列。"""
    a_by = {r["id"]: r for r in a_rows}
    full_rep = full_reg = clean_rep = clean_reg = 0
    reps, regs, excluded = [], [], []
    cov_delta = []
    for br in b_rows:
        ar = a_by.get(br["id"])
        if ar is None:
            continue
        repaired = (not br["passed"]) is False and ar["passed"] is False
        regressed = br["passed"] is False and ar["passed"] is True
        if repaired:
            full_rep += 1
            reps.append(br["id"])
        if regressed:
            full_reg += 1
            regs.append({"id": br["id"], "a_fault": _fault(ar), "b_fault": _fault(br)})
        cov_delta.append(br["point_coverage"] - ar["point_coverage"])
        if _fault(ar) or _fault(br):
            excluded.append(br["id"])
            continue
        if repaired:
            clean_rep += 1
        if regressed:
            clean_reg += 1
    n = len(cov_delta)
    return {"pairs": n, "full_repairs": full_rep, "full_regressions": full_reg,
            "clean_repairs": clean_rep, "clean_regressions": clean_reg,
            "excluded_fault_ids": excluded, "repair_ids": reps, "regression_ids": regs,
            "coverage_delta_mean": round(sum(cov_delta) / n, 4) if n else 0.0}


def _bucket_table(arms: dict, datasets: list[str]) -> list[str]:
    lines = ["--- 每桶通过率四臂矩阵（T / L / G / B；差值列 B-L=图谱净、B-G=循环净）---"]
    for ds in datasets:
        groups = sorted({r["group"] for r in arms["B"] if r["dataset"] == ds})
        lines.append(f"[{ds}] 桶              n    T     L     G     B    B-L    B-G")
        for g in groups + ["总体"]:
            sel = {a: [r for r in rows if r["dataset"] == ds
                       and (g == "总体" or r["group"] == g)]
                   for a, rows in arms.items()}
            n = len(sel["B"])
            if not n:
                continue
            pr = {a: sum(1 for r in rows if r["passed"]) / n for a, rows in sel.items()}
            lines.append(f"{g:<14}{n:>5} {pr['T']:>5.2f} {pr['L']:>5.2f} "
                         f"{pr['G']:>5.2f} {pr['B']:>5.2f} "
                         f"{pr['B'] - pr['L']:>+6.2f} {pr['B'] - pr['G']:>+6.2f}")
    return lines


def _clean(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "_hits"} for r in rows]


async def _main(args) -> None:
    samples = ea._load_datasets(["complex", "stress", "guard"], args.limit)
    if args.ids:
        want = set(args.ids.split(","))
        samples = [s for s in samples if s["id"] in want]
    hashes = {fn: hashlib.sha256((_DS_DIR / fn).read_bytes()).hexdigest()[:16]
              for fn in ("complex_questions.jsonl", "stress_questions.jsonl",
                         "guard_questions.jsonl")}
    suffix = "_smoke" if args.smoke else ""
    _log(f"=== G3 四臂归因评测（T/L/G/B + T_cal 参考）· {datetime.now():%Y-%m-%d %H:%M} ===")
    _log(f"题数 {len(samples)}；臂 T,L,G,B；并发={args.concurrency}；阈值={settings.evidence_confidence_threshold}")
    _log(f"冻结集 hash：{hashes}")
    _log("口径：知识路组件级基准（bypass 上游路由）；同轮干净对 L->B 图谱净、G->B 循环净。")

    eg._install_graph_spy()
    await gateway_startup()
    arms: dict = {}
    try:
        sem = asyncio.Semaphore(args.concurrency)
        t_rows = []
        done = 0
        tasks = [asyncio.create_task(ea._t_one(s, sem)) for s in samples]
        for fut in asyncio.as_completed(tasks):
            t_rows.append(await fut)
            done += 1
            if done % 40 == 0 or done == len(samples):
                _log(f"[T] {done}/{len(samples)} 完成")
        order = {s["id"]: i for i, s in enumerate(samples)}
        t_rows.sort(key=lambda r: order[r["id"]])
        arms["T"] = t_rows
        arms["T_cal"] = [ea._tcal_row(r, s) for r, s in zip(t_rows, samples)]
        arms["L"] = await _run_real_arm(samples, True, False, args.concurrency, "L")
        arms["G"] = await _run_real_arm(samples, False, True, args.concurrency, "G")
        arms["B"] = await _run_real_arm(samples, True, True, args.concurrency, "B")
    finally:
        await gateway_shutdown()

    datasets = ["complex", "stress", "guard"]
    aggs = {a: {ds: {"overall": ea._agg_group([r for r in rows if r["dataset"] == ds]),
                     "groups": {g: ea._agg_group([r for r in rows
                                                  if r["dataset"] == ds and r["group"] == g])
                                for g in sorted({r["group"] for r in rows
                                                 if r["dataset"] == ds})}}
                for ds in datasets} for a, rows in arms.items()}

    hit_ok = [r["id"] for r in arms["B"]
              if (r.get("graph_rec") or {}).get("detected")
              and (r.get("graph_rec") or {}).get("status") == "ok"]
    hit_set = set(hit_ok)
    trig = {a: (sum(1 for r in rows if r["id"] in hit_set and r.get("triggered")) / len(hit_ok)
                if hit_ok else None)
            for a, rows in arms.items() if a in ("L", "G", "B")}
    trig_global = {a: round(sum(1 for r in rows if r.get("triggered")) / len(rows), 3)
                   for a, rows in arms.items() if a in ("L", "G", "B")}
    interaction_ok = (trig["B"] is not None and trig["L"] is not None
                      and trig["B"] < trig["L"] and trig["G"] == 0.0)

    guard_entered = {a: [r["id"] for r in rows if r["dataset"] == "guard"
                         and (r.get("graph_rec") or {}).get("detected")]
                     for a, rows in arms.items() if a in ("G", "B")}
    faq_p95 = {a: round(ea._p95([r["latency_ms"] for r in rows
                                 if r["dataset"] == "guard" and r["group"] == "simple_faq"]), 1)
               for a, rows in arms.items()}
    attribution = {"L_to_B_graph_net": _paired(arms["L"], arms["B"]),
                   "G_to_B_loop_net": _paired(arms["G"], arms["B"]),
                   "T_to_L_disclosure_only": _paired(arms["T"], arms["L"])}
    graph_metrics = {"G": eg._graph_metrics(arms["G"], {s["id"]: s for s in samples}),
                     "B": eg._graph_metrics(arms["B"], {s["id"]: s for s in samples})}

    _log("")
    for a in ("T", "T_cal", "L", "G", "B"):
        for ds in datasets:
            if not any(r["dataset"] == ds for r in arms[a]):
                continue
            _log(f"--- 臂 {a} · {ds} ---")
            _log("桶            n     召回     覆盖   Top1     误拒     混淆     通过     均延迟")
            for g, agg in aggs[a][ds]["groups"].items():
                _log(f"{g:<12}{agg['n']:>5} {agg['section_recall']:>6.2f} "
                     f"{agg['point_coverage']:>6.2f} {agg['top1_fact_coverage']:>6.2f} "
                     f"{agg['refusal_rate']:>6.2f} {agg['confusion_rate']:>6.2f} "
                     f"{agg['pass_rate']:>6.2f} {agg['avg_latency_ms']:>8.0f}")
            o = aggs[a][ds]["overall"]
            _log(f"总体        {o['n']:>5} {o['section_recall']:>6.2f} "
                 f"{o['point_coverage']:>6.2f} {o['top1_fact_coverage']:>6.2f} "
                 f"{o['refusal_rate']:>6.2f} {o['confusion_rate']:>6.2f} "
                 f"{o['pass_rate']:>6.2f} {o['avg_latency_ms']:>8.0f}")
        _log("")
    for line in _bucket_table(arms, datasets):
        _log(line)
    _log("")
    _log(f"[交互指标] 图谱命中ok子集 n={len(hit_ok)} 循环触发率 L={trig['L']} G={trig['G']} B={trig['B']}"
         f"（全局参考 {trig_global}）→ {'过' if interaction_ok else '不过/需解释'}")
    _log(f"[守卫进图] G={guard_entered['G']} B={guard_entered['B']}（应均为空）")
    _log(f"[perf 同口径] guard-simple_faq P95(ms)：{faq_p95}")
    for name, att in attribution.items():
        _log(f"[{name}] 配对{att['pairs']} 全量修复{att['full_repairs']}/回归{att['full_regressions']} "
             f"剔除故障后修复{att['clean_repairs']}/回归{att['clean_regressions']} "
             f"覆盖Δ{att['coverage_delta_mean']:+.4f}")
        if att["regression_ids"]:
            _log(f"    回归案：{att['regression_ids']}")
    _log("")
    _log("口径说明：构造业务规模压力基准，非真实流量；T 为零 LLM 代理锚点；"
         "跨轮参考不与同轮数字混比；组件收益≠生产收益，生产归属由端到端抽检兑现。")

    payload = {
        "meta": {"ts": datetime.now().isoformat(timespec="seconds"), "n": len(samples),
                 "arms": ["T", "T_cal", "L", "G", "B"], "concurrency": args.concurrency,
                 "threshold": settings.evidence_confidence_threshold,
                 "t_cal_threshold": ea.T_CAL_THRESHOLD, "hashes": hashes,
                 "chat_model": settings.chat_model,
                 "graph_config": {"timeout_ms": settings.graph_query_timeout_ms,
                                  "max_rows": settings.graph_max_rows}},
        "aggs": aggs, "bucket_matrix": _bucket_table(arms, datasets),
        "interaction": {"hit_ok_n": len(hit_ok), "hit_ok_ids": hit_ok,
                        "trigger_on_hit_subset": trig, "trigger_global": trig_global,
                        "pass": interaction_ok},
        "guard_entered": guard_entered, "faq_p95_ms": faq_p95,
        "attribution": attribution, "graph_metrics": graph_metrics,
        "cases": {a: _clean(rows) for a, rows in arms.items()},
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    (_OUT_DIR / f"ablation_report{suffix}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (_OUT_DIR / f"ablation_report{suffix}.txt").write_text(
        "\n".join(ea._LINES), encoding="utf-8")
    _log(f"产物：ablation_report{suffix}.{{txt,json}}")


def main() -> None:
    ap = argparse.ArgumentParser(description="G3 四臂归因评测（T/L/G/B + T_cal 参考）")
    ap.add_argument("--ids", default="", help="逗号分隔 id 子集（冒烟/复跑）")
    ap.add_argument("--smoke", action="store_true", help="产物加 _smoke 后缀")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
