"""一键混沌演练:在真实组件/连接层注入故障,运行对应测试,输出
「故障 → 注入层 → 预期行为 → 实际结果」对照表,并落一份 Markdown 报告。

用法(仓库根目录):
    uv run python scripts/chaos_drill.py
    # 或仅控制台不写报告:
    uv run python scripts/chaos_drill.py --no-report

设计:
- 故障矩阵把每个故障映射到一个 pytest node id;脚本以子进程跑这些 node,
  用 --junitxml 解析每个用例的真实结果,不臆测;
- 故障全部在「连接/组件层」注入(milvus_client.acall、store.get/set、
  工具 ainvoke、MCP _get_tools_of、网关 transport),而非数据层假 fixture;
- 不改生产容错代码,只验证既有容错在真实故障下确定生效。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# 故障演练矩阵:7 个故障,覆盖 5 类真实组件(Milvus / 业务库 / Redis / MCP / 上游 HTTP)
DRILLS: list[dict] = [
    {
        "component": "Milvus 向量库",
        "fault": "连接被拒(进程不可用)",
        "layer": "连接层 milvus_client.acall 抛 ConnectionError",
        "node": "tests/resilience/test_end_to_end_faults.py::test_milvus_connection_fault_full_graph_degrades_to_fallback",
        "expected": "检索节点降级 milvus_unavailable → 证据闸走兜底 → 安全话术 + 转人工,落低置信池,不抛异常",
    },
    {
        "component": "Milvus 向量库",
        "fault": "响应超时",
        "layer": "连接层 asyncio.wait_for 超时(acall 慢于 milvus_timeout)",
        "node": "tests/resilience/test_end_to_end_faults.py::test_milvus_timeout_full_graph_degrades_to_fallback",
        "expected": "RetrievalUnavailable(timeout) → 同样兜底 + 转人工,不向用户报错",
    },
    {
        "component": "业务库(订单工具)",
        "fault": "query_order 连接故障",
        "layer": "工具层 spec.tool.ainvoke 抛 ConnectionError",
        "node": "tests/resilience/test_end_to_end_faults.py::test_business_tool_failure_full_graph_offers_transfer_human",
        "expected": "引擎 never-raises 重试 2 次后判失败,节点确定性追加转人工(tool_failure),图正常收敛",
    },
    {
        "component": "Redis 缓存",
        "fault": "读缓存连接失败",
        "layer": "连接层 store.get 抛 ConnectionError",
        "node": "tests/resilience/test_cache_fault.py::test_redis_get_failure_skips_cache_and_still_returns",
        "expected": "transport 吞掉异常、跳过缓存回源,请求正常 200 返回",
    },
    {
        "component": "Redis 缓存",
        "fault": "写缓存连接失败",
        "layer": "连接层 store.set 抛 ConnectionError",
        "node": "tests/resilience/test_cache_fault.py::test_redis_set_failure_does_not_block_response",
        "expected": "回填失败被吞,不影响已成功的上游响应",
    },
    {
        "component": "MCP Server",
        "fault": "单台 server 不可达",
        "layer": "连接层 _get_tools_of 抛 ConnectionError",
        "node": "tests/tools/test_mcp_client.py::test_one_server_down_degrades_gracefully",
        "expected": "清单发现跳过该 server,其余工具正常,记不可达日志,不拖垮",
    },
    {
        "component": "上游 HTTP(LLM 网关)",
        "fault": "连续失败触发熔断并拒绝",
        "layer": "传输层全失败 + 熔断器状态机",
        "node": "tests/gateway/test_transport.py::test_circuit_opens_after_final_failure_and_rejects_without_network",
        "expected": "重试耗尽后熔断打开、后续请求直接拒绝;恢复后半开探测(状态机见 test_circuit)",
    },
]


def _node_func_name(node_id: str) -> str:
    return node_id.rsplit("::", 1)[-1]


def run_drills() -> tuple[list[dict], int]:
    """跑全部演练 node,返回带实际结果的矩阵与 pytest 退出码。"""
    nodes = [d["node"] for d in DRILLS]
    with tempfile.TemporaryDirectory() as tmp:
        junit = Path(tmp) / "chaos.xml"
        env = {**os.environ, "PYTHONUTF8": "1"}
        cmd = [sys.executable, "-m", "pytest", *nodes, "--junitxml", str(junit), "-q"]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        results = _parse_junit(junit)
    for d in DRILLS:
        d["actual"] = results.get(_node_func_name(d["node"]), "未执行/未采集")
    return DRILLS, proc.returncode


def _parse_junit(junit: Path) -> dict[str, str]:
    """从 junit XML 取 函数名 → 通过/失败。"""
    out: dict[str, str] = {}
    if not junit.exists():
        return out
    root = ET.fromstring(junit.read_text(encoding="utf-8"))
    for case in root.iter("testcase"):
        name = case.get("name", "")
        failed = any(case.find(tag) is not None for tag in ("failure", "error"))
        out[name] = "失败" if failed else "通过"
    return out


def _all_passed(rows: list[dict]) -> bool:
    return all(r["actual"] == "通过" for r in rows)


def print_console(rows: list[dict]) -> None:
    print("\n========== 混沌演练结果(真实组件/连接层故障注入)==========\n")
    for i, r in enumerate(rows, 1):
        mark = "OK " if r["actual"] == "通过" else "XX "
        print(f"{mark}{i}. [{r['component']}] {r['fault']}")
        print(f"     注入层 : {r['layer']}")
        print(f"     预期   : {r['expected']}")
        print(f"     实际   : {r['actual']}\n")
    total = len(rows)
    ok = sum(1 for r in rows if r["actual"] == "通过")
    print(f"==================== {ok}/{total} 个故障按预期容错 ====================")


def write_report(rows: list[dict], returncode: int) -> Path:
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 混沌演练报告(真实组件/连接层故障注入)",
        "",
        f"- 演练时间:{ts}",
        f"- 演练入口:`scripts/chaos_drill.py`(pytest 子进程 + junit 解析)",
        f"- 故障总数:{len(rows)};按预期容错:{sum(1 for r in rows if r['actual'] == '通过')}",
        f"- pytest 退出码:{returncode}",
        "- 口径:故障在连接/组件层注入,非数据层假 fixture;全程不连真实外部中间件,可在 CI 复现。",
        "",
        "| # | 组件 | 故障 | 注入层 | 预期行为 | 实际结果 |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['component']} | {r['fault']} | {r['layer']} | {r['expected']} | {r['actual']} |")
    lines += [
        "",
        "## 恢复能力(非一次性跳过)",
        "",
        "熔断器 closed→open→half-open→closed 全状态机由 `tests/gateway/test_circuit.py` 验证;",
        "Milvus 故障后第二次恢复可正常 RAG 由 `tests/graph/test_confidence_gate.py::test_milvus_recovery_allows_normal_rag` 验证。",
        "",
    ]
    report = REPO_ROOT / "docs" / "reports" / "混沌演练报告.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="一键混沌演练")
    parser.add_argument("--no-report", action="store_true", help="只输出控制台,不写 Markdown 报告")
    args = parser.parse_args()

    rows, returncode = run_drills()
    print_console(rows)
    if not args.no_report:
        report = write_report(rows, returncode)
        print(f"报告已写入:{report.relative_to(REPO_ROOT)}")
    return 0 if _all_passed(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
