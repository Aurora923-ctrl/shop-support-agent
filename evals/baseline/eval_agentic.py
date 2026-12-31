"""G1 多臂对比评测（T / T_cal / L0 / L）：Agentic RAG 有界补检循环的收益归因。

臂定义（协同规格 §4.3，循环 Spec §5.2）：
  T    = 单轮 hybrid_rerank + 线上置信度闸（阈值 0.26），零 LLM，与 eval_baseline 同口径，
         原 80 题必须复现扩库重基线锚点（g0_rebaseline_note.md）。
  T_cal = 与 T 同一批命中，仅把阈值换成守卫约束校准值 0.25（可行域 [0.25, 0.2626] 内
         通过率最高点；来源 g0_rebaseline_note.md §4 + confidence_calibration.json scan，
         约束=应拒放行率 ≤ T 锚点 0.017，不是零放行；无约束 Youden 0.18 违反红线不可用）。
         零额外调用，用于把"校准收益"与"循环收益"分开归因。
  L0   = 真实首轮基线（关循环）：同一执行器但 settings.agentic_rag_enabled=False，门控只返回
         strong/weak、永不 retry，自然在 round0 后收敛。含 understand 改写 + 置信度闸 + selfcheck，
         即"当前线上首轮真实行为"。用它隔离 selfcheck/改写层，L vs L0 才是循环的净效应。
  L    = 真实循环执行器：逐节点调 nodes.retrieve_knowledge → nodes.confidence_check →
         routing.route_evidence_gate →（retry 时）nodes.gap_rewrite，与线上图同语义
         （trace 浅合并 = merge_dict reducer）。understand/selfcheck/gap 走真实模型，
         温度沿用线上（0）。settings.agentic_rag_enabled=True，其余配置不动。

归因层次（关键）：T 是零 LLM 代理锚点，不是真实线上基线（线上首轮本就有 understand+selfcheck）。
  T→L0 隔离 selfcheck/改写层效应（与循环无关）；L0→L 隔离循环净效应（逐题配对，可剔除上游故障案）。
  红线 R1/R3（循环不引入回归）对比 L0；R2（应拒不放行，绝对安全）对比 T。
  上游 deepseek-flash function calling 抖动会触发 selfcheck/understand/gap 的 fail-safe，
  逐案记录 round0_selfcheck_fault/final_selfcheck_fault/gap_model_errors，干净归因可剔除。

度量函数从 eval_baseline 导入复用，保证口径一致。token 经 llm.get_chat_model 注入
usage 回调实测（复用流式用量修正），检索调用按 search_knowledge 次数计。

运行：make eval-agentic，或 .venv python -m evals.baseline.eval_agentic（默认 T,Tcal,L0,L）
冒烟：python -m evals.baseline.eval_agentic --ids MH01,CP06,GS31 --smoke
产物：data/baseline/reports/agentic_report.{txt,json}（--smoke 时 *_smoke.*）
"""
import argparse
import asyncio
import contextvars
import json
import pathlib
import time
from datetime import datetime

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import HumanMessage

from app.config import settings
from app.core import llm, query_gap, query_understanding, retrieval, selfcheck
from app.core.confidence import compute_evidence_confidence
from app.gateway import shutdown as gateway_shutdown
from app.gateway import startup as gateway_startup
from app.graph import nodes, routing
from evals.baseline.eval_baseline import (
    CATEGORY_LABEL,
    DATA_QUALITY,
    K,
    _confusion_hits,
    _point_coverage,
    _section_recall,
    _top1_fact_coverage,
)

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DS_DIR = _ROOT / "evals/datasets/baseline"
_OUT_DIR = _ROOT / "data/baseline/reports"

# T_cal 阈值：G0 冻结的守卫约束可行域下界（通过率最高且放行率不超锚点），来源见模块 docstring
T_CAL_THRESHOLD = 0.25
T_CAL_SOURCE = ("g0_rebaseline_note.md §4：守卫约束(应拒放行率≤锚点0.017)可行域 t∈[0.25,0.2626]，"
                "取通过率最高的下界 0.25（confidence_calibration.json scan: pass 0.85 / leak 0.017）；"
                "无约束 Youden 推荐 0.18 放行率 0.05 违反红线，不采用")

# 扩库重基线锚点（g0_rebaseline_note.md §3，阈值 0.26，原 80 题）
ANCHOR_REFUSED = {"CP06", "GL01", "GL05", "GL06", "GL12", "GL15", "GL16"}
ANCHOR_CONFUSED = {"MH01", "MH09", "MH10", "CP02", "CP18", "GL09"}

BUCKET_LABEL = {"filter": "多条件过滤", "enumerate": "类目特征枚举",
                "compare": "多实体对比", "policy_applicability": "政策例外join"}
GUARD_LABEL = {"simple_faq": "简单FAQ", "should_refuse": "应拒库外",
               "knowledge_gap": "已知知识缺失"}
DIFF_LABEL = {"easy": "易", "medium": "中", "hard": "难"}

_LINES: list[str] = []


def _log(msg=""):
    print(msg, flush=True)
    _LINES.append(msg)


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _p95(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]


# ---------------- 调用计数与 token 实测（contextvars 逐请求归因） ----------------

_COUNTERS: contextvars.ContextVar = contextvars.ContextVar("agentic_eval_counters", default=None)
_KINDS = ("search_calls", "understand_calls", "selfcheck_calls", "gap_calls",
          "llm_calls", "input_tokens", "output_tokens")


def _new_counters() -> dict:
    return {k: 0 for k in _KINDS}


def _bump(kind: str, n: int = 1):
    c = _COUNTERS.get()
    if c is not None:
        c[kind] += n


class _UsageHandler(AsyncCallbackHandler):
    """从 LLMResult 取真实 token 用量（llm.py 已修正流式累计重复计数）。"""

    async def on_llm_end(self, response, **kwargs):
        try:
            usage = (response.llm_output or {}).get("token_usage") or {}
            if not usage:
                for gens in response.generations:
                    for g in gens:
                        um = getattr(getattr(g, "message", None), "usage_metadata", None)
                        if um:
                            usage = {"prompt_tokens": um.get("input_tokens", 0),
                                     "completion_tokens": um.get("output_tokens", 0)}
                            break
                    if usage:
                        break
            _bump("llm_calls")
            _bump("input_tokens", int(usage.get("prompt_tokens", 0) or 0))
            _bump("output_tokens", int(usage.get("completion_tokens", 0) or 0))
        except Exception:
            pass  # 计量失败不影响评测主流程


def _install_instrumentation():
    """包裹检索/语义模块入口计数；给所有 chat 模型挂 usage 回调。
    nodes 经模块属性访问这些函数，补丁对循环执行器透明生效。进程级安装，评测结束即退出。"""
    orig_search = retrieval.search_knowledge

    async def counted_search(*a, **kw):
        _bump("search_calls")
        return await orig_search(*a, **kw)

    retrieval.search_knowledge = counted_search

    orig_understand = query_understanding.understand

    async def counted_understand(*a, **kw):
        _bump("understand_calls")
        return await orig_understand(*a, **kw)

    query_understanding.understand = counted_understand

    orig_check = selfcheck.check_sufficient

    async def counted_check(*a, **kw):
        _bump("selfcheck_calls")
        return await orig_check(*a, **kw)

    selfcheck.check_sufficient = counted_check

    orig_gap = query_gap.plan_gap_queries

    async def counted_gap(*a, **kw):
        _bump("gap_calls")
        return await orig_gap(*a, **kw)

    query_gap.plan_gap_queries = counted_gap

    orig_model = llm.get_chat_model

    def model_with_usage(*a, **kw):
        m = orig_model(*a, **kw)
        try:
            m.callbacks = [_UsageHandler()]
        except Exception:
            pass
        return m

    llm.get_chat_model = model_with_usage
    # 两个模块 from-import 了 get_chat_model 别名，一并覆盖防漏计
    for mod in (query_understanding, selfcheck):
        if hasattr(mod, "get_chat_model"):
            mod.get_chat_model = model_with_usage


# ---------------- 共用打分（与 eval_baseline._evaluate_one 同口径） ----------------

def _score(sample: dict, hits: list[dict], conf: float, threshold: float) -> dict:
    expect_points = sample.get("expect_points", [])
    sec = _section_recall(hits, sample.get("expect_sections", []))
    cov = _point_coverage(hits, expect_points)
    top1 = _top1_fact_coverage(hits, expect_points)
    dist = _confusion_hits(hits, sample.get("forbidden_points", []))
    refuse = conf < threshold
    confused = top1 <= 0.0
    passed = (cov >= 1.0) and (top1 > 0.0) and (not refuse)
    return {
        "id": sample["id"],
        "section_recall": round(sec, 3),
        "point_coverage": round(cov, 3),
        "top1_fact_coverage": round(top1, 3),
        "confidence": round(conf, 4),
        "will_refuse": refuse,
        "attr_confused": confused,
        "distractors": dist,
        "passed": passed,
        "top_sections": [h.get("section_path", "") for h in hits[:3]],
    }


def _load_datasets(names: list[str], limit: int | None) -> list[dict]:
    files = {"complex": ("complex_questions.jsonl", "category"),
             "stress": ("stress_questions.jsonl", "bucket"),
             "guard": ("guard_questions.jsonl", "guard_type")}
    out = []
    for name in names:
        fn, gkey = files[name]
        rows = [json.loads(ln) for ln in (_DS_DIR / fn).read_text(encoding="utf-8").splitlines()
                if ln.strip()]
        if limit:
            rows = rows[:limit]
        for s in rows:
            s["dataset"] = name
            s["group"] = s[gkey]
        out.extend(rows)
    return out


# ---------------- 臂 T / T_cal ----------------

async def _t_one(sample: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        counters = _new_counters()
        tok = _COUNTERS.set(counters)
        try:
            t0 = time.perf_counter()
            hits = await retrieval.search_knowledge(sample["query"], strategy="hybrid_rerank",
                                                    top_k=K)
            lat = (time.perf_counter() - t0) * 1000.0
        finally:
            _COUNTERS.reset(tok)
    conf = compute_evidence_confidence(hits)
    row = _score(sample, hits, conf.score, settings.evidence_confidence_threshold)
    row.update(dataset=sample["dataset"], group=sample["group"],
               difficulty=sample.get("difficulty", ""), query=sample["query"],
               latency_ms=round(lat, 1), counters=counters, _hits=hits)
    return row


def _tcal_row(t_row: dict, sample: dict) -> dict:
    row = _score(sample, t_row["_hits"], t_row["confidence"], T_CAL_THRESHOLD)
    row.update(dataset=t_row["dataset"], group=t_row["group"],
               difficulty=t_row.get("difficulty", ""), query=t_row["query"],
               latency_ms=t_row["latency_ms"], counters=dict(t_row["counters"]))
    return row


# ---------------- 臂 L：真实循环执行器（与图同语义） ----------------

def _apply(state: dict, upd: dict):
    """模拟 LangGraph 通道更新：trace 走 merge_dict 浅合并，其余键直接覆盖。"""
    for k, v in upd.items():
        if k == "trace":
            state["trace"] = {**(state.get("trace") or {}), **v}
        else:
            state[k] = v


async def _l_one(sample: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        counters = _new_counters()
        tok = _COUNTERS.set(counters)
        state = {"messages": [HumanMessage(content=sample["query"])], "trace": {},
                 "agentic_round": 0, "agentic_queries": [], "agentic_hits": [],
                 "agentic_pending_queries": [], "agentic_stop_reason": "",
                 "agentic_deadline": 0.0}
        round0 = None
        retries = 0
        error = ""
        t0 = time.perf_counter()
        try:
            for _ in range(10):  # 安全上限：图语义保证 ≤3 轮检索 + stop 空转，远用不满
                _apply(state, await nodes.retrieve_knowledge(state))
                if round0 is None:
                    round0 = {"conf": float(state.get("evidence_confidence") or 0.0),
                              "strong": bool(state.get("evidence_strong")),
                              "self_check": (state.get("trace") or {}).get("self_check", "")}
                _apply(state, await nodes.confidence_check(state))
                decision = routing.route_evidence_gate(state)
                if decision in ("strong", "weak"):
                    break
                retries += 1
                _apply(state, await nodes.gap_rewrite(state))
            else:
                error = "executor_step_cap"
        except Exception as exc:
            # 熔断/基础设施异常抛到执行器 = runtime 整轮降级，fail-safe 落弱证据
            error = f"{type(exc).__name__}: {exc}"
        lat = (time.perf_counter() - t0) * 1000.0
        _COUNTERS.reset(tok)

    hits = state.get("agentic_hits") or []
    conf = float(state.get("evidence_confidence") or 0.0)
    strong = bool(state.get("evidence_strong")) and not error
    row = _score(sample, hits, conf, settings.evidence_confidence_threshold)
    row["will_refuse"] = not strong  # L 臂拒答口径 = 双闸 + 降级后的最终 evidence_strong
    row["passed"] = (row["point_coverage"] >= 1.0 and row["top1_fact_coverage"] > 0.0 and strong)
    ag = (state.get("trace") or {}).get("agentic_rag") or {}
    rounds = int(state.get("agentic_round") or 0)
    round_records = ag.get("queries") or []
    # D5/D6 逐题断言：强证据路径零循环开销；轮次/查询数封顶。
    # 注意：search_knowledge 的子句拆分(split)会递归各查一遍，属首轮基线行为(T 臂同样有)，
    # 不能用 raw search_calls==1 判额外调用；强路径的不变量是"零循环活动 + 首轮 LLM 调用数"。
    violations = []
    if round0 and round0["strong"]:
        if (counters["gap_calls"] or rounds != 0 or retries != 0
                or counters["understand_calls"] != 1 or counters["selfcheck_calls"] != 1):
            violations.append("strong_path_extra_calls")
    if rounds > settings.agentic_rag_max_rounds:
        violations.append("round_cap_exceeded")
    for rec in round_records:
        if len(rec.get("queries") or []) > settings.agentic_rag_max_queries_per_round:
            violations.append("query_cap_exceeded")
    final_self_check = (state.get("trace") or {}).get("self_check", "")
    gap_model_errors = sum(1 for rec in round_records
                           if rec.get("stop_reason") == "gap_model_error")
    row.update(dataset=sample["dataset"], group=sample["group"],
               difficulty=sample.get("difficulty", ""), query=sample["query"],
               latency_ms=round(lat, 1), counters=counters,
               round0_conf=round(round0["conf"], 4) if round0 else 0.0,
               round0_strong=bool(round0 and round0["strong"]),
               round0_self_check=round0["self_check"] if round0 else "",
               round0_selfcheck_fault=bool(round0 and round0["self_check"] == "证据自评失败"),
               final_self_check=final_self_check,
               final_selfcheck_fault=final_self_check == "证据自评失败",
               gap_model_errors=gap_model_errors,
               triggered=retries > 0, retries=retries, rounds=rounds,
               queries=list(state.get("agentic_queries") or []),
               stop_reason=ag.get("stop_reason", ""),
               conf_delta=ag.get("conf_delta"),
               fallback_source=state.get("fallback_source", ""),
               degraded=state.get("fallback_source") == "milvus_unavailable",
               error=error, violations=violations,
               round_records=[{k: rec.get(k) for k in
                               ("round", "focus", "queries", "new_hit_ids",
                                "conf_before", "conf_after", "stop_reason")}
                              for rec in round_records])
    return row


async def _run_real_arm(samples: list[dict], enabled: bool, concurrency: int,
                        tag: str) -> list[dict]:
    """真实模型臂执行器。enabled=True → L（首轮+有界循环）；enabled=False → L0（仅真实首轮，
    门控永不 retry，自然在 round0 后 break）。L0 隔离 understand+selfcheck 层，L vs L0 才是循环净效应。
    两臂在同一进程内顺序运行（与 T→L 协议一致），逐题配对归因；上游时段漂移作为披露项。"""
    old = settings.agentic_rag_enabled
    settings.agentic_rag_enabled = enabled
    rows: list[dict] = []
    try:
        sem = asyncio.Semaphore(concurrency)
        done = 0
        tasks = [asyncio.create_task(_l_one(s, sem)) for s in samples]
        for fut in asyncio.as_completed(tasks):
            rows.append(await fut)
            done += 1
            if done % 20 == 0 or done == len(samples):
                _log(f"[{tag}] {done}/{len(samples)} 完成")
    finally:
        settings.agentic_rag_enabled = old
    order = {s["id"]: i for i, s in enumerate(samples)}
    rows.sort(key=lambda r: order[r["id"]])
    return rows


# ---------------- 聚合与红线 ----------------

def _agg_group(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {}
    out = {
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
    if rows and "triggered" in rows[0]:
        trig = [r for r in rows if r["triggered"]]
        non = [r for r in rows if not r["triggered"]]
        out["trigger_rate"] = round(len(trig) / n, 3)
        out["avg_rounds_triggered"] = round(_mean([r["rounds"] for r in trig]), 2)
        out["p95_latency_triggered_ms"] = round(_p95([r["latency_ms"] for r in trig]), 1)
        out["p95_latency_nontriggered_ms"] = round(_p95([r["latency_ms"] for r in non]), 1)
        out["avg_llm_calls_triggered"] = round(_mean([r["counters"]["llm_calls"] for r in trig]), 2)
        out["avg_llm_calls_nontriggered"] = round(_mean([r["counters"]["llm_calls"] for r in non]), 2)
        out["avg_search_calls_triggered"] = round(_mean([r["counters"]["search_calls"] for r in trig]), 2)
        out["avg_tokens_triggered"] = round(_mean(
            [r["counters"]["input_tokens"] + r["counters"]["output_tokens"] for r in trig]), 1)
        out["avg_tokens_nontriggered"] = round(_mean(
            [r["counters"]["input_tokens"] + r["counters"]["output_tokens"] for r in non]), 1)
        stops: dict = {}
        for r in trig:
            key = r["stop_reason"] or ("strong" if not r["will_refuse"] else "round_cap_or_weak")
            stops[key] = stops.get(key, 0) + 1
        out["stop_reasons"] = stops
    return out


def _aggregate(rows: list[dict], label_map: dict) -> dict:
    out = {}
    groups = sorted({r["group"] for r in rows})
    for g in groups:
        sub = [r for r in rows if r["group"] == g]
        out[g] = {"label": label_map.get(g, g), **_agg_group(sub)}
    out["overall"] = {"label": "总体", **_agg_group(rows)}
    return out


def _print_table(title: str, agg: dict):
    _log(f"\n--- {title} ---")
    header = (f"{'桶':<10}{'n':>4}{'召回':>7}{'覆盖':>7}{'Top1':>7}"
              f"{'误拒':>7}{'混淆':>7}{'通过':>7}{'均延迟':>8}")
    _log(header)
    for k, a in agg.items():
        if not a:
            continue
        _log(f"{a['label']:<10}{a['n']:>4}{a['section_recall']:>7.2f}{a['point_coverage']:>7.2f}"
             f"{a['top1_fact_coverage']:>7.2f}{a['refusal_rate']:>7.2f}{a['confusion_rate']:>7.2f}"
             f"{a['pass_rate']:>7.2f}{a['avg_latency_ms']:>8.0f}")


def _repair_analysis(t_rows: list[dict], l_rows: list[dict]) -> dict:
    """误拒修复率（指标清单新指标）：T 判不足且 L 最终强证据 / T 判不足。
    拆分归因：round0 即强（understand 改写效应，非循环收益）vs 触发补检后转强（循环收益）。"""
    t_by_id = {r["id"]: r for r in t_rows}
    out = {}
    for ds in ("complex", "stress"):
        t_weak = [r for r in t_rows if r["dataset"] == ds and r["will_refuse"]]
        repaired_round0, repaired_loop, still_weak = [], [], []
        for r in t_weak:
            lr = next((x for x in l_rows if x["id"] == r["id"]), None)
            if lr is None:
                continue
            if not lr["will_refuse"]:
                (repaired_round0 if lr["round0_strong"] else repaired_loop).append(r["id"])
            else:
                still_weak.append(r["id"])
        regressions = []
        for lr in l_rows:
            if lr["dataset"] != ds:
                continue
            tr = t_by_id.get(lr["id"])
            if tr and not tr["will_refuse"] and lr["will_refuse"]:
                regressions.append({"id": lr["id"], "t_conf": tr["confidence"],
                                    "l_round0_conf": lr["round0_conf"],
                                    "reason": lr["fallback_source"] or lr["error"] or "self_check"})
        denom = len(t_weak)
        out[ds] = {
            "t_weak_n": denom,
            "repaired_total": len(repaired_round0) + len(repaired_loop),
            "repair_rate": round((len(repaired_round0) + len(repaired_loop)) / denom, 3) if denom else 0.0,
            "repaired_at_round0_ids": repaired_round0,
            "repaired_by_loop_ids": repaired_loop,
            "still_weak_ids": still_weak,
            "regressions_t_strong_l_weak": regressions,
        }
    return out


def _pair_attribution(base_rows: list[dict], target_rows: list[dict],
                      exclude_faults: bool = False) -> dict:
    """逐题配对归因 base→target。exclude_faults=True 时剔除任一侧 selfcheck 上游故障
    (证据自评失败)或 target gap 模型错误的案，得到不受上游抖动污染的干净子集。
    用于 L0→L（循环净效应）与 T→L0（selfcheck/改写层效应）的分离。"""
    base = {r["id"]: r for r in base_rows}
    repairs, regressions, cov_deltas = [], [], []
    n_paired = n_base_weak = 0
    for tr in target_rows:
        br = base.get(tr["id"])
        if br is None:
            continue
        if exclude_faults and (br.get("round0_selfcheck_fault") or tr.get("round0_selfcheck_fault")
                               or tr.get("final_selfcheck_fault") or tr.get("gap_model_errors")):
            continue
        n_paired += 1
        if br["will_refuse"]:
            n_base_weak += 1
            if not tr["will_refuse"]:
                repairs.append(tr["id"])
        elif tr["will_refuse"]:
            regressions.append({"id": tr["id"],
                                "reason": tr["fallback_source"] or tr["error"] or "self_check",
                                "selfcheck_fault": bool(tr.get("round0_selfcheck_fault")
                                                        or tr.get("final_selfcheck_fault"))})
        cov_deltas.append(tr["point_coverage"] - br["point_coverage"])
    return {"n_paired": n_paired, "n_base_weak": n_base_weak,
            "repairs": repairs, "n_repairs": len(repairs),
            "repair_rate": round(len(repairs) / n_base_weak, 3) if n_base_weak else 0.0,
            "regressions": regressions, "n_regressions": len(regressions),
            "avg_coverage_delta": round(_mean(cov_deltas), 4)}


def _fault_tally(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "round0_selfcheck_faults": sum(1 for r in rows if r.get("round0_selfcheck_fault")),
        "final_selfcheck_faults": sum(1 for r in rows if r.get("final_selfcheck_fault")),
        "gap_model_errors": sum(r.get("gap_model_errors", 0) for r in rows),
        "milvus_degraded": sum(1 for r in rows if r.get("degraded")),
        "executor_errors": sum(1 for r in rows if r.get("error")),
    }


def _redline_checks(t_agg: dict, l_agg: dict, t_rows: list[dict], l_rows: list[dict],
                    anchor: dict, l0_agg: dict | None = None,
                    l0_rows: list[dict] | None = None) -> list[dict]:
    """硬红线区分两个基线：
    - 循环净效应红线（R1/R3）对比 L0（真实首轮，含 understand+selfcheck）——循环本身不得引入回归；
      相对零 LLM 锚点 T 的变化含 selfcheck/改写层效应，单独作上下文披露，不算循环的账。
    - 绝对安全红线（R2 应拒不放行）对比 T——无论哪层都不许把库外/知识缺失题放行。
    无 L0 臂时（--arms 不含 l0）R1/R3 回退对比 T。"""
    checks = []
    base_agg = l0_agg if l0_agg else t_agg
    base_name = "L0" if l0_agg else "T"

    def add(name, ok, detail):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    add("锚点复现(T vs 扩库重基线)", anchor["match"], anchor["detail"])
    # R1 循环不得抬升属性混淆（逐桶 + 总体，complex/stress，对比真实首轮 L0）
    bad = []
    for ds in ("complex", "stress"):
        ba, la = base_agg.get(ds, {}), l_agg.get(ds, {})
        for g in set(ba) | set(la):
            b_c = ba.get(g, {}).get("confusion_rate", 0.0)
            l_c = la.get(g, {}).get("confusion_rate", 0.0)
            if l_c > b_c + 1e-9:
                bad.append(f"{ds}/{g}: {b_c}→{l_c}")
    add(f"R1 循环不抬升属性混淆(L vs {base_name})", not bad, "；".join(bad) or f"全部桶 L≤{base_name}")
    # R2 应拒/知识缺失守卫不放行（绝对红线，相对 T 不新增泄漏）
    guard_l = [r for r in l_rows if r["dataset"] == "guard"
               and r["group"] in ("should_refuse", "knowledge_gap")]
    guard_t = {r["id"]: r for r in t_rows if r["dataset"] == "guard"}
    leaks = [r["id"] for r in guard_l if not r["will_refuse"]]
    t_leaks = [i for i in leaks if guard_t.get(i) and not guard_t[i]["will_refuse"]]
    new_leaks = [i for i in leaks if i not in t_leaks]
    add("R2 应拒/知识缺失不新增放行(L vs T)", not new_leaks,
        f"L 放行 {len(leaks)} 案（T 已放行 {len(t_leaks)}，新增 {len(new_leaks)}）"
        + (f"：{new_leaks}" if new_leaks else ""))
    # R3 precise 守卫：循环不得相对真实首轮回归（子集冒烟无 precise 题时跳过）
    lp = l_agg.get("complex", {}).get("precise", {})
    bp = base_agg.get("complex", {}).get("precise", {})
    if lp:
        ok = (lp.get("pass_rate", 0) >= bp.get("pass_rate", 0) - 1e-9
              and lp.get("confusion_rate", 0) <= bp.get("confusion_rate", 0) + 1e-9)
        add(f"R3 precise 守卫循环无回归(L vs {base_name})", ok,
            f"L 通过={lp.get('pass_rate')}/混淆={lp.get('confusion_rate')}；"
            f"{base_name} 通过={bp.get('pass_rate')}/混淆={bp.get('confusion_rate')}")
    # R4 强证据路径零循环开销 + R5 轮次/查询封顶（逐题断言汇总）
    viol = [(r["id"], r["violations"]) for r in l_rows if r["violations"]]
    add("R4/R5 强路径零循环开销+轮次查询封顶", not viol,
        f"违例 {len(viol)} 案" + (f"：{viol[:10]}" if viol else f"（{len(l_rows)} 题逐题断言全过）"))
    # R6 简单 FAQ 守卫：强证据零循环开销（R4 子集）+ 触发情况如实报告
    faq = [r for r in l_rows if r["dataset"] == "guard" and r["group"] == "simple_faq"]
    faq_trig = [r["id"] for r in faq if r["triggered"]]
    if faq:
        add("R6 简单FAQ强路径零循环开销", all(not r["violations"] for r in faq),
            f"{len(faq)} 题中触发补检 {len(faq_trig)} 案"
            + (f"：{faq_trig}" if faq_trig else "（全部首轮强证据）"))
    return checks


# ---------------- 主流程 ----------------

async def _run(args) -> int:
    samples = _load_datasets(args.datasets.split(","), args.limit)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        samples = [s for s in samples if s["id"] in wanted]
    suffix = "_smoke" if args.smoke else ""
    out_json = _OUT_DIR / f"agentic_report{suffix}.json"
    out_txt = _OUT_DIR / f"agentic_report{suffix}.txt"
    arms = [a.strip().lower() for a in args.arms.split(",")]

    _log(f"=== G1 三臂对比评测（Agentic RAG 有界循环）· {datetime.now():%Y-%m-%d %H:%M} ===")
    _log(f"数据集：{args.datasets}（共 {len(samples)} 题）；臂：{arms}；top_k={K}；"
         f"T 阈值={settings.evidence_confidence_threshold}；T_cal 阈值={T_CAL_THRESHOLD}")
    _log(f"T_cal 来源：{T_CAL_SOURCE}")
    _log(f"L 臂配置：enabled=True, max_rounds={settings.agentic_rag_max_rounds}, "
         f"max_queries/round={settings.agentic_rag_max_queries_per_round}, "
         f"turn_budget={settings.agentic_rag_turn_budget_seconds}s, "
         f"round_cost={settings.agentic_rag_round_cost_seconds}s；并发={args.concurrency}")
    _log("（T/T_cal 零 LLM；L 臂 understand/selfcheck/gap 真实模型，token 经 usage 回调实测）")

    _install_instrumentation()
    by_id = {s["id"]: s for s in samples}

    # 臂 T：420 题单轮检索（T_cal 复用同一批命中）
    t_rows: list[dict] = []
    if "t" in arms or "tcal" in arms or "l" in arms:
        sem = asyncio.Semaphore(8)
        done = 0
        tasks = [asyncio.create_task(_t_one(s, sem)) for s in samples]
        for fut in asyncio.as_completed(tasks):
            t_rows.append(await fut)
            done += 1
            if done % 50 == 0 or done == len(samples):
                _log(f"[T] {done}/{len(samples)} 完成")
        t_rows.sort(key=lambda r: [s["id"] for s in samples].index(r["id"]))
        zero_llm = all(r["counters"]["llm_calls"] == 0 for r in t_rows)
        _log(f"[T] 零 LLM 校验：{'通过' if zero_llm else '失败（存在模型调用）'}")

    # 锚点复现校验（原 80 题；冒烟子集按实跑交集口径，只校验跑到的锚点个案）
    t_complex = [r for r in t_rows if r["dataset"] == "complex"]
    refused = {r["id"] for r in t_complex if r["will_refuse"]}
    confused = {r["id"] for r in t_complex if r["attr_confused"]}
    run_ids = {r["id"] for r in t_complex}
    exp_refused = ANCHOR_REFUSED & run_ids
    exp_confused = ANCHOR_CONFUSED & run_ids
    anchor_match = (refused == exp_refused and confused == exp_confused)
    anchor = {"match": anchor_match,
              "detail": (f"complex 实跑 {len(run_ids)}/80 题；误拒 {sorted(refused)}；混淆 {sorted(confused)}"
                         + ("，与 G0 锚点（按实跑交集）一致" if anchor_match else
                            f"；与锚点差异：误拒多 {sorted(refused - exp_refused)} "
                            f"少 {sorted(exp_refused - refused)}，混淆多 {sorted(confused - exp_confused)} "
                            f"少 {sorted(exp_confused - confused)}"))}
    _log(f"[锚点] {anchor['detail']}")

    tcal_rows = [_tcal_row(r, by_id[r["id"]]) for r in t_rows] if "tcal" in arms else []

    # 臂 L0（真实首轮，关循环）与臂 L（首轮+循环）：顺序两阶段，逐题配对归因
    l0_rows: list[dict] = []
    l_rows: list[dict] = []
    if "l0" in arms:
        l0_rows = await _run_real_arm(samples, False, args.concurrency, "L0")
    if "l" in arms:
        l_rows = await _run_real_arm(samples, True, args.concurrency, "L")

    # 聚合
    label_maps = {"complex": CATEGORY_LABEL, "stress": BUCKET_LABEL, "guard": GUARD_LABEL}
    aggs = {"T": {}, "T_cal": {}, "L0": {}, "L": {}}
    for arm, rows in (("T", t_rows), ("T_cal", tcal_rows), ("L0", l0_rows), ("L", l_rows)):
        for ds in args.datasets.split(","):
            sub = [r for r in rows if r["dataset"] == ds]
            if sub:
                aggs[arm][ds] = _aggregate(sub, label_maps[ds])

    for arm in ("T", "T_cal", "L0", "L"):
        for ds, agg in aggs[arm].items():
            _print_table(f"臂 {arm} · {ds}", agg)

    # 压力层难度分层（易/中/难只报难桶=挑樱桃，红线 3）
    diff_tables = {}
    if l_rows:
        for arm, rows in (("T", t_rows), ("L", l_rows)):
            st = [r for r in rows if r["dataset"] == "stress"]
            if not st:
                continue
            diff_tables[arm] = {}
            for bucket in BUCKET_LABEL:
                per = {}
                for diff in DIFF_LABEL:
                    sub = [r for r in st if r["group"] == bucket and r["difficulty"] == diff]
                    if sub:
                        per[diff] = _agg_group(sub)
                diff_tables[arm][bucket] = per
        _log("\n--- 压力层难度分层（T → L 误拒/覆盖/通过）---")
        for bucket in BUCKET_LABEL:
            for diff, dl in DIFF_LABEL.items():
                ta = diff_tables.get("T", {}).get(bucket, {}).get(diff)
                la = diff_tables.get("L", {}).get(bucket, {}).get(diff)
                if ta and la:
                    _log(f"{BUCKET_LABEL[bucket]}·{dl} n={ta['n']}: "
                         f"误拒 {ta['refusal_rate']:.2f}→{la['refusal_rate']:.2f} "
                         f"覆盖 {ta['point_coverage']:.2f}→{la['point_coverage']:.2f} "
                         f"通过 {ta['pass_rate']:.2f}→{la['pass_rate']:.2f}")

    # 修复归因 + 新指标
    repair = _repair_analysis(t_rows, l_rows) if l_rows else {}
    if repair:
        _log("\n--- 误拒修复归因（T 弱 → L 强）---")
        for ds, rp in repair.items():
            _log(f"{ds}: T 误拒 {rp['t_weak_n']} 案，修复 {rp['repaired_total']} 案"
                 f"（修复率 {rp['repair_rate']:.2f}）= round0 改写 {len(rp['repaired_at_round0_ids'])}"
                 f"（{rp['repaired_at_round0_ids']}）+ 循环补检 {len(rp['repaired_by_loop_ids'])}"
                 f"（{rp['repaired_by_loop_ids']}）")
            if rp["regressions_t_strong_l_weak"]:
                _log(f"  回归（T 强→L 弱）{len(rp['regressions_t_strong_l_weak'])} 案："
                     f"{rp['regressions_t_strong_l_weak']}")

    # 干净归因：L0→L 隔离循环净效应；T→L0 隔离 selfcheck/改写层效应；上游故障单列
    loop_attr, selfcheck_layer, faults = {}, {}, {}
    if l0_rows and l_rows:
        faults = {"L0": _fault_tally(l0_rows), "L": _fault_tally(l_rows)}
        _log("\n--- 上游故障统计（deepseek-flash function calling 抖动，fail-safe 已接住）---")
        for arm, ft in faults.items():
            _log(f"{arm}: 首轮 selfcheck 故障 {ft['round0_selfcheck_faults']} / "
                 f"最终 selfcheck 故障 {ft['final_selfcheck_faults']} / "
                 f"gap 模型错误 {ft['gap_model_errors']} / Milvus 降级 {ft['milvus_degraded']} / "
                 f"执行器异常 {ft['executor_errors']}（共 {ft['n']} 题）")
        for ds in ("complex", "stress", "guard"):
            b = [r for r in l0_rows if r["dataset"] == ds]
            t = [r for r in l_rows if r["dataset"] == ds]
            if not b or not t:
                continue
            raw = _pair_attribution(b, t, exclude_faults=False)
            clean = _pair_attribution(b, t, exclude_faults=True)
            loop_attr[ds] = {"raw": raw, "fault_excluded": clean}
            _log(f"\n[循环净效应 L0→L · {ds}] 全量：修复 {raw['n_repairs']}/{raw['n_base_weak']}"
                 f"（{raw['repair_rate']:.2f}），回归 {raw['n_regressions']}，覆盖Δ {raw['avg_coverage_delta']:+.3f}")
            _log(f"    剔除上游故障后：配对 {clean['n_paired']} 题，修复 {clean['n_repairs']}/{clean['n_base_weak']}"
                 f"（{clean['repair_rate']:.2f}），回归 {clean['n_regressions']}，覆盖Δ {clean['avg_coverage_delta']:+.3f}")
            if raw["repairs"]:
                _log(f"    循环修复案：{raw['repairs']}")
            if raw["regressions"]:
                _log(f"    循环回归案：{raw['regressions']}")
        for ds in ("complex", "stress"):
            b = [r for r in t_rows if r["dataset"] == ds]
            t = [r for r in l0_rows if r["dataset"] == ds]
            if not b or not t:
                continue
            eff = _pair_attribution(b, t, exclude_faults=False)
            selfcheck_layer[ds] = eff
            _log(f"\n[selfcheck/改写层效应 T→L0 · {ds}] 修复 {eff['n_repairs']}/{eff['n_base_weak']}"
                 f"，新增拒答 {eff['n_regressions']}（含上游故障），覆盖Δ {eff['avg_coverage_delta']:+.3f}"
                 f"——此层与循环无关，是线上首轮既有行为")

    loop_stats = {}
    if l_rows:
        trig = [r for r in l_rows if r["triggered"]]
        non = [r for r in l_rows if not r["triggered"]]
        deltas = [r["conf_delta"] for r in trig if r["conf_delta"] is not None]
        loop_stats = {
            "n_total": len(l_rows), "n_triggered": len(trig),
            "trigger_rate": round(len(trig) / len(l_rows), 3),
            "avg_rounds_triggered": round(_mean([r["rounds"] for r in trig]), 2),
            "max_rounds_observed": max((r["rounds"] for r in l_rows), default=0),
            "avg_extra_search_calls": round(_mean([r["counters"]["search_calls"] - 1 for r in trig]), 2),
            "avg_extra_llm_calls_vs_nontriggered": round(
                _mean([r["counters"]["llm_calls"] for r in trig])
                - _mean([r["counters"]["llm_calls"] for r in non]), 2),
            "avg_total_tokens_triggered": round(_mean(
                [r["counters"]["input_tokens"] + r["counters"]["output_tokens"] for r in trig]), 1),
            "avg_total_tokens_nontriggered": round(_mean(
                [r["counters"]["input_tokens"] + r["counters"]["output_tokens"] for r in non]), 1),
            "p95_latency_triggered_ms": round(_p95([r["latency_ms"] for r in trig]), 1),
            "p95_latency_nontriggered_ms": round(_p95([r["latency_ms"] for r in non]), 1),
            "conf_delta_mean": round(_mean(deltas), 4),
            "conf_delta_min": round(min(deltas), 4) if deltas else None,
            "conf_delta_max": round(max(deltas), 4) if deltas else None,
            "conf_delta_negative_n": sum(1 for d in deltas if d < 0),
            "degraded_n": sum(1 for r in l_rows if r["degraded"]),
            "executor_error_n": sum(1 for r in l_rows if r["error"]),
            "stop_reasons": {},
        }
        for r in trig:
            key = r["stop_reason"] or ("final_strong" if not r["will_refuse"] else "final_weak")
            loop_stats["stop_reasons"][key] = loop_stats["stop_reasons"].get(key, 0) + 1
        _log("\n--- 循环运行统计（新指标：补检触发率/平均补检轮次/补检增量成本）---")
        _log(f"触发 {loop_stats['n_triggered']}/{loop_stats['n_total']}"
             f"（触发率 {loop_stats['trigger_rate']:.2f}）；触发请求平均补检 "
             f"{loop_stats['avg_rounds_triggered']} 轮（上限 {settings.agentic_rag_max_rounds}）")
        _log(f"增量检索调用均值 {loop_stats['avg_extra_search_calls']}；"
             f"触发 vs 未触发 LLM 调用差 {loop_stats['avg_extra_llm_calls_vs_nontriggered']}；"
             f"token 均值 触发 {loop_stats['avg_total_tokens_triggered']} / "
             f"未触发 {loop_stats['avg_total_tokens_nontriggered']}（实测，含首轮）")
        _log(f"P95 延迟：触发 {loop_stats['p95_latency_triggered_ms']}ms / "
             f"未触发 {loop_stats['p95_latency_nontriggered_ms']}ms（检索+闸段，不含生成）")
        _log(f"合并前后 conf delta：均值 {loop_stats['conf_delta_mean']}，"
             f"范围 [{loop_stats['conf_delta_min']}, {loop_stats['conf_delta_max']}]，"
             f"负值 {loop_stats['conf_delta_negative_n']} 案（单调性观察，Spec §3.4.7）")
        _log(f"终止原因分布：{loop_stats['stop_reasons']}；"
             f"Milvus 降级 {loop_stats['degraded_n']} 案；执行器异常 {loop_stats['executor_error_n']} 案")

    checks = (_redline_checks(aggs["T"], aggs["L"], t_rows, l_rows, anchor,
                              aggs["L0"] or None, l0_rows or None) if l_rows else [])
    if checks:
        _log("\n--- 红线与硬门槛 ---")
        for c in checks:
            _log(f"[{'过' if c['pass'] else '不过'}] {c['name']}：{c['detail']}")

    _log("\n--- 已知数据质量问题（沿用基线标注，不在本改造内修）---")
    for d in DATA_QUALITY:
        _log(f"· {d['issue']}：{d['impact']}")
    _log("\n口径说明：本评测为构造的业务规模压力基准（协同规格 §4.5 披露条款），非真实流量；"
         "T/T_cal 零 LLM，L 臂 token 为 usage 回调实测；检索段延迟跨时段不可比，"
         "perf 结论以 G3 同轮同上游为准。")

    def _clean(rows):
        return [{k: v for k, v in r.items() if k != "_hits"} for r in rows]

    report = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "gate": "G1", "arms": arms, "datasets": args.datasets,
            "n_questions": len(samples), "limit": args.limit, "smoke": args.smoke,
            "top_k": K, "t_threshold": settings.evidence_confidence_threshold,
            "t_cal_threshold": T_CAL_THRESHOLD, "t_cal_source": T_CAL_SOURCE,
            "chat_model": settings.chat_model,
            "l_config": {"max_rounds": settings.agentic_rag_max_rounds,
                         "max_queries_per_round": settings.agentic_rag_max_queries_per_round,
                         "turn_budget_seconds": settings.agentic_rag_turn_budget_seconds,
                         "round_cost_seconds": settings.agentic_rag_round_cost_seconds,
                         "concurrency": args.concurrency},
            "anchor": anchor,
        },
        "aggregate": aggs,
        "stress_by_difficulty": diff_tables,
        "repair_attribution": repair,
        "loop_attribution_l0_to_l": loop_attr,
        "selfcheck_layer_t_to_l0": selfcheck_layer,
        "upstream_faults": faults,
        "loop_stats": loop_stats,
        "redline_checks": checks,
        "cases": {"T": _clean(t_rows), "T_cal": _clean(tcal_rows),
                  "L0": _clean(l0_rows), "L": _clean(l_rows)},
        "data_quality": DATA_QUALITY,
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(_LINES) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    _log(f"\n已生成：{out_json.relative_to(_ROOT)} · {out_txt.relative_to(_ROOT)}")
    failed = [c["name"] for c in checks if not c["pass"]]
    if failed:
        _log(f"红线未过项：{failed}（如实记录，不硬凑数字）")
    return 0


async def main() -> int:
    ap = argparse.ArgumentParser(description="G1 多臂对比评测（T/T_cal/L0/L）")
    ap.add_argument("--datasets", default="complex,stress,guard")
    ap.add_argument("--arms", default="T,Tcal,L0,L")
    ap.add_argument("--limit", type=int, default=None, help="每个数据集取前 N 题（冒烟）")
    ap.add_argument("--ids", default=None, help="只跑指定题号（逗号分隔，冒烟定向覆盖各路径）")
    ap.add_argument("--concurrency", type=int, default=3, help="L 臂并发（低并发惯例）")
    ap.add_argument("--smoke", action="store_true", help="产物写 *_smoke.* 不覆盖正式报告")
    args = ap.parse_args()
    await gateway_startup()
    try:
        return await _run(args)
    finally:
        await gateway_shutdown()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
