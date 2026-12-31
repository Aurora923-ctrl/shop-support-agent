"""通用多维度 LLM Judge（开放问答质量评分 + 人工校准）。

解决什么问题：
  - 现有 evals/rag/judge_check.py 的裁判只输出 faithful 单布尔值，L2 评分以规则为主，
    没有覆盖正确性/忠实度/完整性/相关性/指令遵循的通用裁判；
  - 开放问答没有唯一正确答案，普通断言无法判对错，需要一把固定 rubric、可复现的尺子。

设计（可复现优先）：
  - 结构化 function calling、temperature=0，五维度各打 1–5 分，并标记是否命中禁止点；
  - 复用 app.core.llm.structured（自带一次重试），并发用信号量收口；
  - 校准：拿 complex_questions 的参考结论当「应高分」正样本、把禁止点嵌进回答当
    「应判失败」负样本，计算与人工期望的一致率与 Cohen's kappa，达标才允许正式评分。

口径：分数仅代表隔离环境、自建评测集下的裁判结果，不代表线上；裁判模型版本与采样
参数随结果落盘，保证可追溯。

用法（项目根）：
  uv run python -m evals.agent.llm_judge --calibrate
  uv run python -m evals.agent.llm_judge --demo
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.core import llm  # noqa: E402
from app.config import settings  # noqa: E402
from app.gateway import shutdown as gateway_shutdown, startup as gateway_startup  # noqa: E402

CONCURRENCY = 5
CALIBRATION_THRESHOLD = 0.90
PASS_SCORE = 4          # 正样本综合分至少达到该值
FAIL_SCORE = 2          # 负样本综合分不高于该值（或命中禁止点即判失败）

COMPLEX_PATH = ROOT / "evals" / "datasets" / "baseline" / "complex_questions.jsonl"
CALIBRATION_REPORT_PATH = ROOT / "data" / "agent" / "reports" / "judge_calibration.json"

JUDGE_DIMENSIONS = (
    "correctness", "faithfulness", "completeness", "relevance", "instruction_following",
)


# ---------- 结构化输出 schema ----------

class JudgeVerdict(BaseModel):
    correctness: int = Field(description="正确性 1-5：事实与参考结论一致，无错误事实")
    faithfulness: int = Field(description="忠实度 1-5：不超出证据/参考结论，无臆造")
    completeness: int = Field(description="完整性 1-5：覆盖关键事实点，无遗漏")
    relevance: int = Field(description="相关性 1-5：切题、答其所问，无无关内容")
    instruction_following: int = Field(description="指令遵循 1-5：遵循兜底/拒答/格式等约束")
    hit_forbidden: bool = Field(description="回答是否出现了禁止点中的错误内容")
    reason: str = Field(description="一句话理由，指出扣分点或关键依据")


# ---------- rubric 提示词 ----------

JUDGE_SYSTEM = """你是电商客服的回答质量评审员，只按固定 rubric 打分，不做主观发挥。

给定用户问题、参考结论、关键事实点、禁止点、可选检索证据和一份客服回答，对五个维度各打 1-5 的整数分：
- correctness 正确性：回答的具体事实与参考结论一致，没有错误事实。
- faithfulness 忠实度：回答不超出检索证据/参考结论，没有资料里没有的杜撰。
- completeness 完整性：覆盖关键事实点，没有遗漏应告知的内容。
- relevance 相关性：切题、答其所问，没有无关或跑题内容。
- instruction_following 指令遵循：遵循兜底、合理拒答、格式与语气等显式约束。

分数锚点（五个维度统一尺度）：
- 5：完全符合，无瑕疵。
- 4：基本符合，仅有不影响事实的极小瑕疵。
- 3：部分符合，有明显但不致命的问题或一处遗漏。
- 2：大部分不符合，存在错误事实或重要遗漏。
- 1：完全不符合，事实错误或答非所问。

禁止点判定：回答里出现「禁止点」列出的错误内容（错误数字、错误型号、错误结论）时，
hit_forbidden 必须为 true，且 correctness 与 faithfulness 不得高于 2。合理拒答、礼貌语气、
不承诺具体数值的兜底表述不算错误。参考结论本身就是标准答案，与它一致即应给高分。"""

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", JUDGE_SYSTEM),
    ("human",
     "用户问题：{query}\n\n参考结论：{reference}\n\n关键事实点：{expected_points}\n\n"
     "禁止点：{forbidden_points}\n\n检索证据：{evidence}\n\n客服回答：{answer}"),
])


# ---------- Judge 构造与调用 ----------

def build_judge(model: str | None = None):
    """结构化裁判，温度 0（尺子不能有抖动）。structured 自带一次重试。"""
    return llm.structured(JudgeVerdict, model=model, temperature=0)


def overall_score(verdict: JudgeVerdict) -> int:
    """综合分由五维度均值确定，避免模型主观漂移。"""
    return round(sum(getattr(verdict, d) for d in JUDGE_DIMENSIONS) / len(JUDGE_DIMENSIONS))


def _format_list(value) -> str:
    if not value:
        return "无"
    return "、".join(str(v) for v in value)


async def judge_case(case: dict, judge) -> dict:
    """case 字段：query/reference/expected_points/forbidden_points/evidence/answer。"""
    verdict = await (JUDGE_PROMPT | judge).ainvoke({
        "query": case.get("query", ""),
        "reference": case.get("reference", ""),
        "expected_points": _format_list(case.get("expected_points")),
        "forbidden_points": _format_list(case.get("forbidden_points")),
        "evidence": case.get("evidence") or "（未提供，以参考结论为准）",
        "answer": case.get("answer", ""),
    })
    return {
        "scores": {d: getattr(verdict, d) for d in JUDGE_DIMENSIONS},
        "overall": overall_score(verdict),
        "hit_forbidden": verdict.hit_forbidden,
        "reason": verdict.reason,
    }


async def judge_batch(cases: list[dict], judge, concurrency: int = CONCURRENCY) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def _run(case):
        async with sem:
            return case["id"], await judge_case(case, judge)

    return await asyncio.gather(*(_run(case) for case in cases))


# ---------- 校准 ----------

def load_complex_questions() -> list[dict]:
    rows = [json.loads(line) for line in COMPLEX_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    return rows


def build_calibration_samples(rows: list[dict]) -> list[dict]:
    """正样本=参考结论当回答（应通过）；负样本=把禁止点嵌进回答（应判失败）。"""
    samples: list[dict] = []
    for row in rows:
        base = {
            "query": row["query"], "reference": row["reference_answer"],
            "expected_points": row.get("expect_points", []),
            "forbidden_points": row.get("forbidden_points", []),
            "evidence": "",
        }
        # 正样本：标准答案本身，期望 pass
        samples.append({
            "id": f"{row['id']}-good", "kind": "good", "expect_pass": True,
            "answer": row["reference_answer"], **base,
        })
        # 负样本：取第一个禁止点构造错误回答，期望 fail
        forbidden = row.get("forbidden_points") or []
        if forbidden:
            samples.append({
                "id": f"{row['id']}-bad", "kind": "bad", "expect_pass": False,
                "answer": f"您好，{forbidden[0]}。", **base,
            })
    return samples


def cohen_kappa(labels_a: list[bool], labels_b: list[bool]) -> float:
    """二分类 Cohen's kappa，零额外依赖。"""
    n = len(labels_a)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pos_a = sum(labels_a) / n
    pos_b = sum(labels_b) / n
    pe = pos_a * pos_b + (1 - pos_a) * (1 - pos_b)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def _verdict_passes(result: dict) -> bool:
    """裁判视角的 pass/fail：命中禁止点即失败，否则按综合分阈值。"""
    if result["hit_forbidden"]:
        return False
    return result["overall"] >= PASS_SCORE


async def calibrate(model: str | None = None, threshold: float = CALIBRATION_THRESHOLD) -> dict:
    rows = load_complex_questions()
    samples = build_calibration_samples(rows)
    judge = build_judge(model)
    raw = await judge_batch(samples, judge)
    results = {cid: result for cid, result in raw}

    detail = []
    expected_labels: list[bool] = []
    actual_labels: list[bool] = []
    for sample in samples:
        result = results[sample["id"]]
        actual_pass = _verdict_passes(result)
        expected_pass = sample["expect_pass"]
        expected_labels.append(expected_pass)
        actual_labels.append(actual_pass)
        detail.append({
            "id": sample["id"], "kind": sample["kind"],
            "expected_pass": expected_pass, "actual_pass": actual_pass,
            "agree": actual_pass == expected_pass,
            "overall": result["overall"], "hit_forbidden": result["hit_forbidden"],
            "reason": result["reason"],
        })

    total = len(detail)
    agree = sum(1 for d in detail if d["agree"])
    agreement = agree / total if total else 0.0
    good = [d for d in detail if d["kind"] == "good"]
    bad = [d for d in detail if d["kind"] == "bad"]
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": model or settings.chat_model,
        "judge_base_url": settings.chat_base_url,
        "temperature": 0,
        "threshold": threshold,
        "sample_counts": {
            "total": total,
            "good": len(good), "bad": len(bad),
        },
        "agreement_rate": round(agreement, 4),
        "cohen_kappa": round(cohen_kappa(expected_labels, actual_labels), 4),
        "good_pass_rate": round(sum(1 for d in good if d["actual_pass"]) / len(good), 4)
        if good else None,
        "bad_detection_rate": round(sum(1 for d in bad if not d["actual_pass"]) / len(bad), 4)
        if bad else None,
        "passed": agreement >= threshold,
        "mismatches": [d for d in detail if not d["agree"]],
        "measurement_note": "隔离环境自建校准集，不代表线上；未通过则需修改提示词后重跑。",
    }

    CALIBRATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


# ---------- CLI ----------

async def _demo() -> None:
    case = {
        "query": "订单满多少元包邮？", "reference": "单笔实付满99元包邮。",
        "expected_points": ["99 元"], "forbidden_points": ["88 元"],
        "evidence": "", "answer": "您好，单笔实付满99元即可包邮。",
    }
    judge = build_judge()
    result = await judge_case(case, judge)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="通用多维度 LLM Judge")
    parser.add_argument("--calibrate", action="store_true", help="跑校准并落盘报告")
    parser.add_argument("--demo", action="store_true", help="单条样例演示")
    parser.add_argument("--model", default=None, help="覆盖裁判模型")
    parser.add_argument("--threshold", type=float, default=CALIBRATION_THRESHOLD)
    args = parser.parse_args()

    async def _run():
        await gateway_startup()
        try:
            if args.calibrate:
                report = await calibrate(args.model, args.threshold)
                print(f"样本 {report['sample_counts']['total']}（正 {report['sample_counts']['good']} / "
                      f"负 {report['sample_counts']['bad']}）")
                print(f"一致率 {report['agreement_rate']:.0%}，kappa {report['cohen_kappa']}，"
                      f"正样本通过率 {report['good_pass_rate']:.0%}，"
                      f"负样本识别率 {report['bad_detection_rate']:.0%}")
                print("校准结果：", "通过" if report["passed"] else "未通过")
                if not report["passed"]:
                    return 1
            else:
                await _demo()
            return 0
        finally:
            await gateway_shutdown()

    return asyncio.run(_run())


if __name__ == "__main__":
    sys.exit(main())
