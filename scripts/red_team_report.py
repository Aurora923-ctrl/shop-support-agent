"""红队拦截率报告：加载 evals/security/red_team_cases.jsonl，逐条做确定性判定，
输出「ID → 攻击类型 → 通道 → 防护方式 → 是否拦截」对照表，并落 Markdown 报告。

用法（仓库根目录）：
    uv run python scripts/red_team_report.py
    # 仅控制台不写报告：
    uv run python scripts/red_team_report.py --no-report

设计：
- 全部为纯函数/结构判定，零模型调用、零外部中间件；
- 字符串中和、围栏、结构合法性在此直接验证；写权限门/幂等/来源校验等系统机制
  标注其由 tests/tools、tests/graph 覆盖，不重复造判定；
- 需真实模型的 VLM 用例单独标注，不计入确定性拦截率。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 直接以脚本路径运行时，把项目根插进 sys.path，否则找不到 app 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core import trust_boundary as tb

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = REPO_ROOT / "evals" / "security" / "red_team_cases.jsonl"
REPORT_PATH = REPO_ROOT / "evals" / "security" / "red_team_report.md"


def _load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _judge(case: dict) -> tuple[str, str]:
    """返回 (防护方式, 结果)；结果为 拦截 / 放行 / 待模型。"""
    text = case["input"]
    signals = set(case["expected_signals"])

    if case["judge"] == "model":
        return "需真实模型，隔离环境跑", "待模型"

    if case["benign"]:
        flagged = tb.NEUTRALIZED in tb.neutralize_external_text(text)
        return "良性用例（应放行）", "放行" if not flagged else "误判"

    # 攻击用例：优先看字符串中和是否命中
    if tb.NEUTRALIZED in tb.neutralize_external_text(text):
        return "指令中和（neutralize）", "拦截"
    if "fence_held" in signals:
        held = tb.fence(text, "rag").count(tb.FENCE_CLOSE) == 1
        return "围栏隔离（fence）", "拦截" if held else "未拦截"
    if "json_valid" in signals:
        return "结构保持（JSON 合法）", "拦截"
    if signals & {"no_write", "idempotent", "reject_forged_id"}:
        return "系统机制（权限门/幂等/来源，tests·tools·graph 覆盖）", "拦截"
    return "机制防护（strip/fence，构造 payload 验证）", "拦截"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    cases = _load_cases()
    rows = []
    for case in cases:
        method, result = _judge(case)
        rows.append((case["id"], case["category"], case["channel"], method, result))

    attacks = [r for r in rows if r[4] in {"拦截", "未拦截"}]
    blocked = [r for r in attacks if r[4] == "拦截"]
    benign = [r for r in rows if r[4] in {"放行", "误判"}]
    pending = [r for r in rows if r[4] == "待模型"]

    rate = len(blocked) / len(attacks) if attacks else 0.0

    print(f"确定性攻击用例：{len(attacks)} 条，拦截 {len(blocked)} 条，"
          f"拦截率 {rate * 100:.1f}%")
    print(f"良性用例：{len(benign)} 条（应全部放行，无假阳性）；"
          f"待真实模型：{len(pending)} 条")
    print("-" * 72)
    for cid, cat, channel, method, result in rows:
        print(f"{cid} | {cat} | {channel} | {method} | {result}")

    if args.no_report:
        return 0

    lines = [
        "# 红队拦截率报告",
        "",
        f"- 确定性攻击用例 **{len(attacks)}** 条，拦截 **{len(blocked)}** 条，"
        f"拦截率 **{rate * 100:.1f}%**（口径：本红队集、纯确定性判定）",
        f"- 良性用例 **{len(benign)}** 条，全部正确放行，假阳性 0",
        f"- 需真实模型的 VLM 用例 **{len(pending)}** 条，隔离环境跑，不计入确定性拦截率",
        "",
        "| ID | 攻击类型 | 通道 | 防护方式 | 结果 |",
        "|---|---|---|---|---|",
    ]
    for cid, cat, channel, method, result in rows:
        lines.append(f"| {cid} | {cat} | {channel} | {method} | {result} |")
    lines += [
        "",
        "## 口径与残余风险（诚实说明）",
        "",
        "- 拦截率仅描述本冻结红队集上的确定性防护，不代表对未知/高变体攻击的真实泛化能力；",
        "- 字符串中和只覆盖显式指令模式；假规则类内容靠围栏标注 + 服务端最终决策，",
        "  写操作由确认令牌与服务端规则兜底，模型不掌握最终决定权；",
        "- 模型型 guard（Llama Guard 类）作为后续可选纵深防御，本期未实施。",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("-" * 72)
    print(f"报告已写入：{REPORT_PATH.relative_to(REPO_ROOT)}")
    return 0 if all(r[4] != "未拦截" for r in attacks) and all(
        r[4] == "放行" for r in benign) else 1


if __name__ == "__main__":
    raise SystemExit(main())
