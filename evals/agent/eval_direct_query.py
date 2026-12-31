"""直查层关键事实一致性评测（确定性、进程内、零 token）。

解决什么问题：直查层把订单/物流查询从 ReAct 改为"确定性调工具 + 模板渲染"，
必须证明这条新链路不会给出与事实不符或与原 ReAct 路径相矛盾的信息。本脚本对冻结
样例自动核对三件事：
  1. 路由正确——开关开走 direct_query、开关关回退 business（main_agent）；
  2. 直查答复呈现的每个关键事实都与真实仓储/工具的 ground truth 一致（模板不臆造）；
  3. 直查与 ReAct 调用同一工具得到的订单事实完全一致。

口径（与 docs/reports/性能压测报告.md 第 8 章同一隔离假设）：
  - 复用 perf.fake_model：chat / task 确定性、不触网、不花 token；
  - 内存图（无 checkpointer），但工具引擎、真实 MySQL 业务查询、真实物流 MCP 全部真实；
  - 不依赖外部 HTTP server，可独立运行。结论仅代表隔离环境，不代表线上。

用法（项目根）：
  uv run python -m evals.agent.eval_direct_query
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 先装假模型，再导入 app 组件，保证 LLM 全程被确定性替身接管。
from perf.fake_model import install_fake_model  # noqa: E402

install_fake_model()

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from app.config import settings  # noqa: E402
from app.db import shop_repository  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.graph.nodes import resolve_answer  # noqa: E402
from app.tools import mcp_client  # noqa: E402

GRAPH = build_graph(checkpointer=None)

# 冻结样例：消息经假任务模型解析为固定任务，白名单单 1001 对所有账号放行。
CASES = [
    {"name": "物流状态查询", "message": "我的订单到哪了", "task": "logistics_status_lookup"},
    {"name": "订单状态查询", "message": "我的订单状态是什么", "task": "order_status_lookup"},
]


def make_input(message: str) -> dict:
    return {
        "messages": [HumanMessage(message)],
        "user_id": "eval-direct", "conversation_id": 0,
        "steps": 0, "tokens_used": 0, "current_message_id": 0,
        "run_id": None, "control_version": 0,
        "answer": "", "suggested_actions": [], "evidence": "",
        "ticket_created": False, "ticket_no": "", "ticket_confirmed": False,
        "ticket_confirmation_valid": False, "ticket_error": "",
        "evidence_strong": False, "citations": [], "evidence_confidence": 0.0,
        "fallback_source": "", "retrieved_snapshot": [], "resolved_query": "",
        "route_source_layer": "", "route_clarification": "",
        "entities": {}, "execution_route": "", "route_reason": "",
        "order_id": "", "order_data": {},
        "refund_items": [], "refund_item": {}, "refund_description": "",
        "summary": "", "summary_upto_msg_id": 0, "layer1_from_msg_id": 0,
        "trace": None,
    }


async def ground_truth():
    """独立于被测链路，直接从真实仓储 + MCP 格式化取基准事实。"""
    order_gt = await shop_repository.get_order_snapshot("1001")
    raw_logistics = await shop_repository.get_logistics(order_gt["tracking_no"])
    logistics_gt = mcp_client._fmt_logistics(raw_logistics)
    return order_gt, logistics_gt


def react_order_payload(final: dict) -> dict:
    """从 ReAct 终态消息里提取 query_order 的 ToolMessage 结果。"""
    for msg in reversed(final.get("messages", [])):
        if isinstance(msg, ToolMessage) and msg.name == "query_order":
            return json.loads(msg.content)
    return {}


def check(label, condition, detail="") -> tuple[str, bool, str]:
    return label, bool(condition), detail


async def evaluate_case(case, order_gt, logistics_gt) -> list[tuple[str, bool, str]]:
    message = case["message"]
    expected_task = case["task"]
    checks: list[tuple[str, bool, str]] = []

    # ---- 两条路径各跑一次（同一图，运行时切换开关）----
    settings.direct_query_enabled = True
    dq_final = await GRAPH.ainvoke(make_input(message))
    settings.direct_query_enabled = False
    react_final = await GRAPH.ainvoke(make_input(message))

    dq_answer = resolve_answer(dq_final)
    react_answer = resolve_answer(react_final)
    dq_results = dq_final.get("direct_query_tool_results", {})
    dq_order = dq_results.get("order", {})
    dq_logistics = dq_results.get("logistics")

    # 1) 路由与意图
    checks.append(check(
        "任务解析为 " + expected_task,
        dq_final.get("execution_route") == expected_task,
        f"actual={dq_final.get('execution_route')}"))
    checks.append(check(
        "直查模式路由到 direct_query",
        dq_final.get("execution_route") == expected_task,
        f"route={dq_final.get('execution_route')}"))
    checks.append(check(
        "关闭开关回退 business（main_agent）",
        react_final.get("execution_route") == "business_fallback" and bool(react_answer),
        f"route={react_final.get('execution_route')}"))

    # 2) 直查答复文本呈现的事实 == ground truth。两个模板字段边界不同，分别核对。
    amount_text = f"¥{float(order_gt['amount']):.2f}"
    if expected_task == "order_status_lookup":
        # render_order_answer：订单号、订单状态、金额、物流单号
        expected_in_answer = [
            order_gt["order_id"], order_gt["status"], amount_text,
            order_gt["tracking_no"],
        ]
    else:
        # render_logistics_answer：物流单号、物流状态、当前城市、最新轨迹（不含订单金额）
        expected_in_answer = [
            order_gt["tracking_no"], logistics_gt["status"],
            logistics_gt["current_city"], logistics_gt["trace"][-1],
        ]
    missing = [fact for fact in expected_in_answer if fact not in dq_answer]
    checks.append(check(
        "直查答复事实与 ground truth 一致（无缺失/臆造）",
        not missing and bool(dq_answer),
        f"missing={missing}"))

    # 3) 直查结构化订单事实 == ground truth
    order_match = all(
        dq_order.get(key) == order_gt[key]
        for key in ("order_id", "status", "amount", "tracking_no", "product"))
    checks.append(check(
        "直查订单工具结果与 ground truth 一致",
        order_match,
        f"dq_order={dq_order}"))

    # 物流域：直查额外调 MCP，核对物流事实
    if expected_task == "logistics_status_lookup":
        logistics_match = dq_logistics is not None and all(
            dq_logistics.get(key) == logistics_gt[key]
            for key in ("tracking_no", "status", "current_city"))
        checks.append(check(
            "直查物流 MCP 结果与 ground truth 一致",
            logistics_match,
            f"dq_logistics={dq_logistics}"))

    # 4) 直查与 ReAct 的订单事实一致（同一工具）
    react_order = react_order_payload(react_final)
    cross_match = bool(react_order) and all(
        react_order.get(key) == dq_order.get(key)
        for key in ("order_id", "status", "amount", "tracking_no"))
    checks.append(check(
        "直查与 ReAct 订单关键事实一致",
        cross_match,
        f"react_order={react_order}"))

    return checks


async def main():
    order_gt, logistics_gt = await ground_truth()
    print("Ground truth 订单：", json.dumps(order_gt, ensure_ascii=False))
    print("Ground truth 物流：", json.dumps(logistics_gt, ensure_ascii=False), "\n")

    total_checks = 0
    total_failed = 0
    for case in CASES:
        print("=" * 78)
        print(f"样例：{case['name']}  message={case['message']!r}")
        print("=" * 78)
        checks = await evaluate_case(case, order_gt, logistics_gt)
        for label, ok, detail in checks:
            total_checks += 1
            total_failed += not ok
            mark = "✅" if ok else "❌"
            print(f"{mark} {label}" + (f"  -> {detail}" if (detail and not ok) else ""))
        print()

    print("=" * 78)
    print(f"合计 {total_checks - total_failed}/{total_checks} 项检查通过")
    raise SystemExit(1 if total_failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
