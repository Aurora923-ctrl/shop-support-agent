"""端到端路由评测（规格 §7.2，G2 诊断项 / G2-B 路由门仪器）。

跑生产 route_request（规则短路或上下文任务路由）→ RouteDecision 出口，报告：
  - 知识措辞题（complex/stress/guard）落知识路率、改道售前/其他的逐案归因；
  - 购物措辞题（presales_query）留售前率；
  - 图谱 detect 命中 × 实际路由交叉表仅用于知识路诊断，售前不以图谱触发作为正确性标准。

这是"组件收益≠生产收益"（规格 §1.3）的验证仪器：eval_graph 证明知识路组件收益，
本评测证明生产路由会把题送进正确的路。意图段真实 LLM，低并发惯例。

运行：make eval-routing；售前路由抽检使用 --datasets complex,stress,guard,presales。
产物：data/baseline/reports/routing_report.{txt,json}（--smoke 时 *_smoke.*）
"""
import argparse
import asyncio
import hashlib
import json
import pathlib
import random
from datetime import datetime

from langchain_core.messages import HumanMessage

from app.config import settings
from app.core import graph_retrieval as gr
from app.gateway import shutdown as gateway_shutdown
from app.gateway import startup as gateway_startup
from app.graph import nodes
from evals.baseline import eval_agentic as ea

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DS_DIR = _ROOT / "evals/datasets/baseline"
_OUT_DIR = _ROOT / "data/baseline/reports"
_EXPECTATIONS_V2 = _DS_DIR / "routing_expectations_v2.json"
_log = ea._log

_EXPECTED = {"complex": "knowledge", "stress": "knowledge",
             "guard": "knowledge", "presales": "presales_flow"}


def _load(args) -> list[dict]:
    out = []
    for name in args.datasets.split(","):
        name = name.strip()
        if name == "presales":
            fn = _DS_DIR / "presales_query_questions.jsonl"
            if not fn.exists():
                _log("[presales] 冻结集尚未构造（B0），跳过")
                continue
            rows = [json.loads(l) for l in fn.read_text(encoding="utf-8").splitlines() if l.strip()]
            for s in rows:
                s["dataset"] = "presales"
                s["group"] = s.get("condition_type", "presales")
            out.extend(rows)
            continue
        rows = ea._load_datasets([name], None)
        if name == "stress" and args.stress_per_bucket:
            rng = random.Random(42)
            picked = []
            for bucket in ea.BUCKET_LABEL:
                sub = [s for s in rows if s["group"] == bucket]
                picked.extend(rng.sample(sub, min(args.stress_per_bucket, len(sub))))
            rows = picked
        out.extend(rows)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        out = [s for s in out if s["id"] in wanted]
    return out


async def _one(sample: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        q = sample["query"]
        error = ""
        decision = {}
        route, reason = "", ""
        try:
            decision = await nodes.route_request({"messages": [HumanMessage(content=q)]})
            route = decision.get("execution_route", "")
            reason = decision.get("route_reason", "")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        it = gr.detect_structured_graph_intent(q)
        return {
            "id": sample["id"], "dataset": sample["dataset"], "group": sample["group"],
            "query": q, "route": route, "route_reason": reason,
            "execution_route": decision.get("execution_route"), "source_layer": decision.get("route_source_layer"),
            "detect_kind": None if it is None else it.kind,
            "beyond_sql_slots": [] if it is None else it.beyond_sql_slots,
            "expected_route": sample.get(
                "expected_route_override", _EXPECTED.get(sample["dataset"], "knowledge")),
            "error": error,
        }


async def _run(args) -> int:
    samples = _load(args)
    route_expectations = json.loads(_EXPECTATIONS_V2.read_text(encoding="utf-8"))
    overrides = route_expectations.get("overrides") or {}
    for sample in samples:
        override = overrides.get(sample["id"])
        if override:
            sample["expected_route_override"] = override["expected_route"]
    suffix = "_smoke" if args.smoke else ""
    hashes = {}
    for fn in ("complex_questions.jsonl", "stress_questions.jsonl", "guard_questions.jsonl"):
        hashes[fn] = hashlib.sha256((_DS_DIR / fn).read_bytes()).hexdigest()[:16]
    pfn = _DS_DIR / "presales_query_questions.jsonl"
    if pfn.exists():
        hashes["presales_query_questions.jsonl"] = hashlib.sha256(pfn.read_bytes()).hexdigest()[:16]
    hashes[_EXPECTATIONS_V2.name] = hashlib.sha256(_EXPECTATIONS_V2.read_bytes()).hexdigest()[:16]

    _log(f"=== 端到端路由评测 · {datetime.now():%Y-%m-%d %H:%M} ===")
    _log(f"数据集：{args.datasets}（共 {len(samples)} 题）；stress 每桶抽样={args.stress_per_bucket}；"
         f"并发={args.concurrency}；presales_enabled={settings.presales_enabled}/"
         f"min_conf={settings.presales_intent_min_confidence}")
    _log(f"冻结集 hash：{hashes}")

    sem = asyncio.Semaphore(args.concurrency)
    rows = []
    done = 0
    tasks = [asyncio.create_task(_one(s, sem)) for s in samples]
    for fut in asyncio.as_completed(tasks):
        rows.append(await fut)
        done += 1
        if done % 25 == 0 or done == len(samples):
            _log(f"{done}/{len(samples)} 完成")
    order = {s["id"]: i for i, s in enumerate(samples)}
    rows.sort(key=lambda r: order[r["id"]])

    summary = {}
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        dist: dict = {}
        for r in sub:
            key = r["route"] or f"error:{r['error']}"
            dist[key] = dist.get(key, 0) + 1
        landed = [r for r in sub if r["route"] == r["expected_route"]]
        stray = [r for r in sub if r["route"] != r["expected_route"]]
        summary[ds] = {
            "n": len(sub),
            "expected": ("per_case_route_expectations_v2"
                         if any(r["expected_route"] != _EXPECTED.get(ds) for r in sub)
                         else _EXPECTED.get(ds)),
            "landing_rate": round(len(landed) / len(sub), 3) if sub else 0.0,
            "route_dist": dist,
            "stray": [{"id": r["id"], "query": r["query"], "route": r["route"],
                       "reason": r["route_reason"],
                       "execution_route": r["execution_route"], "source_layer": r["source_layer"],
                       "detect_kind": r["detect_kind"],
                       "beyond": r["beyond_sql_slots"]} for r in stray],
        }
        _log(f"\n--- {ds}（期望 {_EXPECTED.get(ds)}）---")
        _log(f"落对路 {len(landed)}/{len(sub)}（{summary[ds]['landing_rate']:.2f}）；分布 {dist}")
        for r in stray[:20]:
            _log(f"  改道 {r['id']} → {r['route']}（{r['route_reason']}，"
                 f"route={r['execution_route']} source={r['source_layer']}，"
                 f"detect={r['detect_kind']}）{r['query']}")

    # detect 命中 × 路由交叉表（超白名单题真实归属，路由 gap 测量）
    cross = {}
    for r in rows:
        if r["dataset"] == "presales":
            continue
        key = ("detect_hit" if r["detect_kind"] else "detect_miss", r["route"] or "error")
        cross["/".join(key)] = cross.get("/".join(key), 0) + 1
    gap_cases = [r for r in rows if r["dataset"] != "presales"
                 and r["expected_route"] == "knowledge"
                 and r["beyond_sql_slots"] and r["route"] == "presales_flow"]
    _log(f"\n--- detect × 路由交叉表（知识措辞题）---\n{cross}")
    _log(f"超白名单条件却落售前的知识题（路由 gap 案）：{len(gap_cases)}")
    for r in gap_cases[:20]:
        _log(f"  {r['id']} beyond={r['beyond_sql_slots']} {r['query']}")

    errors = [r for r in rows if r["error"]]
    if errors:
        _log(f"\n意图调用异常 {len(errors)} 案：{[(r['id'], r['error']) for r in errors][:10]}")

    report = {
        "meta": {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                 "datasets": args.datasets, "n_questions": len(samples),
                 "stress_per_bucket": args.stress_per_bucket, "smoke": args.smoke,
                 "route_expectations_version": route_expectations.get("version"),
                 "dataset_hashes": hashes, "chat_model": settings.chat_model,
                 "presales_enabled": settings.presales_enabled,
                 "presales_min_confidence": settings.presales_intent_min_confidence},
        "summary": summary, "detect_route_cross": cross,
        "routing_gap_cases": gap_cases, "cases": rows,
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_txt = _OUT_DIR / f"routing_report{suffix}.txt"
    out_json = _OUT_DIR / f"routing_report{suffix}.json"
    out_txt.write_text("\n".join(ea._LINES) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    _log(f"\n已生成：{out_json.relative_to(_ROOT)} · {out_txt.relative_to(_ROOT)}")
    return 0


async def main() -> int:
    ap = argparse.ArgumentParser(description="端到端路由评测（真实 route_request→RouteDecision）")
    ap.add_argument("--datasets", default="complex,stress,guard")
    ap.add_argument("--stress-per-bucket", type=int, default=15)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    await gateway_startup()
    try:
        return await _run(args)
    finally:
        await gateway_shutdown()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
