"""场景 1 硬件故障售后联合诊断：多轮脚本化评测集 + 同题消融。

解决什么问题：售后联合诊断（`diagnosis_enabled=True`）在现有
`repair_or_warranty → prepare_ticket` 粗粒度链路上新增了「锁单取证 → 权益快照 →
先排障 → 门禁式动作移交」；必须用同一批题同时跑开/关两臂，证明增益来自诊断链路本身，
而不是换了一组问题。

口径（默认 scripted 档，确定性、进程内、零 token）：
  - 真实 MySQL 种子数据（订单 1001/3001/3002/5002 等）与真实 diagnosis 子图/权益策略/渲染；
  - 路由分类器强制返回 repair_or_warranty（模拟「售后请求已正确分流」后的业务路径）；
  - 规划器用确定性替身替代 LLM（先排障；用户说退款/破损尝试 quality_refund_form，
    排障失败尝试 create_ticket，由真实 entitlement_policy.gate_action 决定放行或剥离）；
  - 每个用例通过固定业务时钟（business_now）验证 7 天 / 48 小时 / 保修月数边界；
  - 同题消融臂：`diagnosis_enabled=False`，同一批用户话语逐轮进入现状 prepare_ticket，
    记录其直接弹出的工单确认草稿（无订单取证/无权益快照/无排障/无门禁）。
  - `--live` 档：不替换路由与规划器，走真实模型网关运行同一题集（结果受模型波动影响，
    需人工复核；脚本对明显偏离标注的用例标红）。

用法（项目根，需 MySQL 已启动并完成种子迁移）：
  uv run python -m evals.agent.eval_diagnosis
  uv run python -m evals.agent.eval_diagnosis --live
  uv run python -m evals.agent.eval_diagnosis --json-out evals/agent/eval_diagnosis_report.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from app.config import settings  # noqa: E402
from app.core import diagnosis_planner  # noqa: E402
from app.core import diagnosis_status as ds  # noqa: E402
from app.core.diagnosis_planner import DiagnosisDecision, _resolve_feedback  # noqa: E402
from app.core.route_classifier import RouteProposal  # noqa: E402
from app.db.base import engine as db_engine  # noqa: E402
from app.graph import diagnosis_flow, nodes  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.graph.runtime import _graph_input  # noqa: E402

# --------------------------------------------------------------------------- #
# 确定性规划器替身（仅 scripted 档；门禁与快照仍走生产代码）
# --------------------------------------------------------------------------- #
_DAMAGE_WORDS = ("破损", "碎了", "裂了", "断了")
_REFUND_WORDS = ("退款", "退货", "退钱")
_HANDOFF_WORDS = ("转人工", "人工客服")


def scripted_decide(
    *, user_text: str, case: dict, snapshot: dict, steps: list[dict],
    allowed_actions: list[str], evidence_notes: list[str],
) -> DiagnosisDecision:
    """确定性替身：模拟一个会先排障、失败后尝试建单、听用户退款诉求但可能越权的规划器。

    是否放行由生产 `entitlement_policy.gate_action` 决定，替身不偷看白名单。
    """
    feedback = _resolve_feedback(user_text)
    if feedback == "resolved":
        return DiagnosisDecision(
            feedback="resolved", symptom_summary="用户反馈问题已解决",
            chosen_step_ids=[], proposed_action="none", reply_text="好的，问题解决就好。",
        )

    proposed = "none"
    if any(w in user_text for w in _REFUND_WORDS) or any(w in user_text for w in _DAMAGE_WORDS):
        proposed = "quality_refund_form"
    elif any(w in user_text for w in _HANDOFF_WORDS):
        proposed = "transfer_human"

    chosen: list[str] = []
    if feedback == "initial":
        if steps:
            chosen = [steps[0]["step_id"]]
            if proposed != "quality_refund_form":
                proposed = "none"
        elif proposed == "none":
            proposed = "create_ticket"
    elif feedback == "tried_failed":
        if proposed == "none":
            proposed = "create_ticket"

    symptom = (case.get("symptoms") or [user_text])[-1]
    return DiagnosisDecision(
        feedback=feedback,
        symptom_summary=str(symptom)[:200],
        chosen_step_ids=chosen,
        proposed_action=proposed,
        ask_user="",
        reply_text="",
    )


async def scripted_gather_evidence(**kwargs) -> list[str]:
    return []


# --------------------------------------------------------------------------- #
# 冻结题集（18 题；期望由真实政策口径与业务流程人工标注）
# --------------------------------------------------------------------------- #
# 说明：
# - now 为注入的固定业务时钟，用于验证签收 48h / 7×24h / 保修月数边界；
# - 所有订单/商品/签收事实来自 sql/016_ecommerce_seed.sql + 退款核验字段迁移后的真实库；
# - expect_stages / expect_actions 按轮次断言；expect_channels 断言终态快照；
# - 消融基线臂对每轮话语单独运行 diagnosis_enabled=False，观察现状 prepare_ticket 行为。
CASES: list[dict[str, Any]] = [
    {
        "id": "diag-01-warranty-troubleshoot-then-ticket",
        "title": "保修期内猫砂盆故障：先排障，失败后预填售后工单",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": ["我的猫砂盆总是报错不转了，能修吗？", "试了，还是不行"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {
                "price_protection_7d": "expired", "shipping_damage_48h": "expired",
                "no_reason_return_7d": "expired", "exchange_7d": "expired",
                "warranty_repair_12m": "in_warranty", "logistics_stalled": "normal",
            },
            "stages": ["troubleshooting_pending", "resolution_ready"],
            "actions": ["none", "create_ticket"],
            "gate_any": False,
            "suggested": ["create_ticket"],
            "audit": ["create_ticket"],
            "attempts": ["troubleshoot_2"],
            "answer_contains": ["订单 1001", "智能猫砂盆", "在保修期内", "7 天无理由退货窗口"],
            "ticket_desc_contains": ["订单1001", "智能猫砂盆", "已尝试排障", "猫砂盆报错", "申请保修/寄修"],
        },
    },
    {
        "id": "diag-02-water-dispenser-warranty-ticket",
        "title": "饮水机不出水：命中饮水机排障步骤，失败后建保修工单",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": ["自动饮水机不出水了，能修吗？", "不行啊，还是不出水"],
        "expect": {
            "order_id": "3001", "product_name": "自动饮水机",
            "channels": {
                "warranty_repair_12m": "in_warranty",
                "no_reason_return_7d": "expired",
                "shipping_damage_48h": "expired",
            },
            "stages": ["troubleshooting_pending", "resolution_ready"],
            "actions": ["none", "create_ticket"],
            "gate_any": False,
            "suggested": ["create_ticket"],
            "audit": ["create_ticket"],
            "attempts": ["troubleshoot_1"],
            "answer_contains": ["订单 3001", "自动饮水机", "在保修期内"],
            "ticket_desc_contains": ["订单3001", "自动饮水机", "饮水机不出水"],
        },
    },
    {
        "id": "diag-03-out-of-warranty-ticket-stripped-to-human",
        "title": "保修过期且超 7 天：排障失败后建单提议被门禁剥离，转人工兜底",
        "user_id": "u-alice",
        "now": "2027-08-01T12:00:00",
        "turns": ["我的猫砂盆总是报错不转了，能修吗？", "试了，还是不行，帮我建个工单"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {
                "warranty_repair_12m": "expired",
                "no_reason_return_7d": "expired",
                "shipping_damage_48h": "expired",
            },
            "stages": ["troubleshooting_pending", "troubleshooting_failed"],
            "actions": ["none", "none"],
            "gate_any": True,
            "suggested": ["transfer_human"],
            "audit": ["transfer_human"],
            "attempts": ["troubleshoot_2"],
            "answer_contains": ["订单 1001", "已超出保修期", "转接人工客服"],
            "answer_forbidden": ["预填一张售后工单", "工单号"],
        },
    },
    {
        "id": "diag-04-expired-refund-request-stripped",
        "title": "保修过期用户直接要退款：质量退款提议被剥离，仅保留排障",
        "user_id": "u-alice",
        "now": "2027-08-01T12:00:00",
        "turns": ["我的猫砂盆坏了，我要申请退款"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {"warranty_repair_12m": "expired", "no_reason_return_7d": "expired"},
            "stages": ["troubleshooting_pending"],
            "actions": ["none"],
            "gate_any": True,
            "suggested": [],
            "audit": [],
            "answer_contains": ["订单 1001", "已超出保修期", "建议先按下面步骤自查"],
            "answer_forbidden": ["可以尝试申请商品退款", "预填"],
        },
    },
    {
        "id": "diag-05-recent-delivery-refund-allowed",
        "title": "签收 45 小时质量问题要求退款：无理由/破损均在窗口，放行预填退款",
        "user_id": "u-alice",
        "now": "2026-07-05T12:00:00",
        "turns": ["刚收到的猫砂盆就坏了，我要申请退款"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {
                "price_protection_7d": "eligible", "shipping_damage_48h": "eligible",
                "no_reason_return_7d": "eligible", "exchange_7d": "eligible",
                "warranty_repair_12m": "in_warranty", "logistics_stalled": "normal",
            },
            "stages": ["resolution_ready"],
            "actions": ["quality_refund_form"],
            "gate_any": False,
            "suggested": ["quality_refund_form"],
            "audit": ["quality_refund_form"],
            "answer_contains": ["订单 1001", "签收 7 天内可申请无理由退货"],
            "refund_fields": {
                "order_id": "1001", "order_item_id": 8,
                "product_name": "智能猫砂盆", "quantity": 1, "line_amount": "899.00",
            },
        },
    },
    {
        "id": "diag-06-damage-48h-boundary-inside",
        "title": "签收 18 小时破损：48h 破损补发窗口内，放行预填退款",
        "user_id": "u-alice",
        "now": "2026-08-05T10:00:00",
        "turns": ["饮水机屏幕碎了，刚收到就破损，我要退款"],
        "expect": {
            "order_id": "3001", "product_name": "自动饮水机",
            "channels": {
                "shipping_damage_48h": "eligible", "no_reason_return_7d": "eligible",
                "warranty_repair_12m": "in_warranty",
            },
            "stages": ["resolution_ready"],
            "actions": ["quality_refund_form"],
            "gate_any": False,
            "suggested": ["quality_refund_form"],
            "audit": ["quality_refund_form"],
            "answer_contains": ["订单 3001", "签收 7 天内可申请无理由退货"],
            "refund_fields": {
                "order_id": "3001", "order_item_id": 10,
                "product_name": "自动饮水机", "quantity": 1, "line_amount": "129.00",
            },
        },
    },
    {
        "id": "diag-07-seven-day-boundary-plus-one-second",
        "title": "签收 7×24h+1 秒：无理由/换货过期，退款提议被剥离",
        "user_id": "u-alice",
        "now": "2026-08-11T16:00:01",
        "turns": ["饮水机坏了，我要退款"],
        "expect": {
            "order_id": "3001", "product_name": "自动饮水机",
            "channels": {
                "price_protection_7d": "expired", "shipping_damage_48h": "expired",
                "no_reason_return_7d": "expired", "exchange_7d": "expired",
                "warranty_repair_12m": "in_warranty",
            },
            "stages": ["troubleshooting_pending"],
            "actions": ["none"],
            "gate_any": True,
            "suggested": [],
            "audit": [],
            "answer_contains": ["订单 3001", "签收已超过 7 天无理由退货窗口", "建议先按下面步骤自查"],
            "answer_forbidden": ["可以尝试申请商品退款"],
        },
    },
    {
        "id": "diag-08-seven-day-boundary-exact",
        "title": "签收正好 7×24h：无理由退货仍 eligible，放行预填退款",
        "user_id": "u-alice",
        "now": "2026-08-11T16:00:00",
        "turns": ["饮水机坏了，我要退款"],
        "expect": {
            "order_id": "3001", "product_name": "自动饮水机",
            "channels": {
                "shipping_damage_48h": "expired", "no_reason_return_7d": "eligible",
                "exchange_7d": "eligible", "warranty_repair_12m": "in_warranty",
            },
            "stages": ["resolution_ready"],
            "actions": ["quality_refund_form"],
            "gate_any": False,
            "suggested": ["quality_refund_form"],
            "audit": ["quality_refund_form"],
            "answer_contains": ["订单 3001", "签收 7 天内可申请无理由退货"],
            "refund_fields": {
                "order_id": "3001", "order_item_id": 10,
                "product_name": "自动饮水机", "quantity": 1, "line_amount": "129.00",
            },
        },
    },
    {
        "id": "diag-09-resolved-closes-without-action",
        "title": "排障后用户反馈已解决：关闭诊断，不发工单/退款卡",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": ["我的猫砂盆总是报错不转了，能修吗？", "好了，解决了"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {"warranty_repair_12m": "in_warranty"},
            "stages": ["troubleshooting_pending", "closed"],
            "actions": ["none", "none"],
            "gate_any": False,
            "suggested": [],
            "audit": [],
            "answer_contains": ["问题已经解决", "没有创建工单或退款申请"],
            "answer_forbidden": ["预填"],
        },
    },
    {
        "id": "diag-10-cancel-command",
        "title": "排障中说“算了”：取消诊断，不产生任何动作",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": ["我的猫砂盆总是报错不转了，能修吗？", "算了"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {"warranty_repair_12m": "in_warranty"},
            "stages": ["troubleshooting_pending", "cancelled"],
            "actions": ["none", "cancelled"],
            "gate_any": False,
            "suggested": [],
            "audit": [],
            "answer_contains": ["已取消本次售后诊断", "未创建工单或退款申请"],
        },
    },
    {
        "id": "diag-11-handoff-archives-diagnosis",
        "title": "排障中转人工：立即人工入口，活跃诊断归档且不自动建单",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": ["我的猫砂盆总是报错不转了，能修吗？", "转人工"],
        "expect": {
            "order_id": None, "product_name": None,  # 归档后 diagnostic_case 清空
            "channels": None,
            "stages": ["troubleshooting_pending", "archived"],
            "actions": ["none", "transfer_human"],
            "gate_any": False,
            "suggested": ["transfer_human"],
            "audit": [],
            "answer_contains": ["人工客服入口", "不会自动创建工单"],
            "answer_forbidden": ["预填"],
        },
    },
    {
        "id": "diag-12-fresh-catfood-refund-stripped",
        "title": "生鲜猫粮（不支持无理由）要求退款：商品属性排除退款，门禁剥离后转人工",
        "user_id": "u-carol",
        "now": "2026-07-25T12:00:00",
        "turns": ["订单 5001 的猫粮坏了，我要退款"],
        "expect": {
            "order_id": "5001", "product_name": "猫粮",
            "channels": {
                "no_reason_return_7d": "excluded_by_product_flag",
                "exchange_7d": "eligible", "price_protection_7d": "eligible",
                "shipping_damage_48h": "expired", "warranty_repair_12m": "in_warranty",
            },
            "stages": ["resolution_ready"],
            "actions": ["transfer_human"],
            "gate_any": True,
            "suggested": ["transfer_human"],
            "audit": ["transfer_human"],
            "answer_contains": ["订单 5001", "该商品属于定制/生鲜/不支持无理由退货类目", "转接人工客服"],
            "answer_forbidden": ["可以尝试申请商品退款"],
        },
    },
    {
        "id": "diag-13-unshipped-or-in-transit-stalled",
        "title": "未签收且物流停滞超 48 小时：不误发退款，按物流停滞渠道预填售后工单",
        "user_id": "u-carol",
        "now": "2026-12-29T12:00:00",
        "turns": ["订单 2002 的猫粮还没到，物流一直不动"],
        "expect": {
            "order_id": "2002", "product_name": "猫粮",
            "channels": {
                "shipping_damage_48h": "not_delivered",
                "no_reason_return_7d": "excluded_by_product_flag",
                "exchange_7d": "unverified", "warranty_repair_12m": "unverified",
                "logistics_stalled": "stalled_over_48h",
            },
            "stages": ["resolution_ready"],
            "actions": ["create_ticket"],
            "gate_any": False,
            "suggested": ["create_ticket"],
            "audit": ["create_ticket"],
            "answer_contains": ["订单 2002", "签收时间 未知时间", "保修资格暂时无法核验"],
            "ticket_desc_contains": ["订单2002", "猫粮", "申请售后处理"],
        },
    },
    {
        "id": "diag-14-unpaid-non-electronic-no-ticket",
        "title": "待付款猫抓板要报修：无任何正向渠道，建单提议被剥离并转人工",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": ["订单 3002 的猫抓板断了，我要报修"],
        "expect": {
            "order_id": "3002", "product_name": "猫抓板",
            "channels": {
                "price_protection_7d": "expired", "shipping_damage_48h": "not_delivered",
                "no_reason_return_7d": "unverified", "exchange_7d": "unverified",
                "warranty_repair_12m": "non_electronic", "logistics_stalled": "unknown",
            },
            "stages": ["resolution_ready"],
            "actions": ["transfer_human"],
            "gate_any": True,
            "suggested": ["transfer_human"],
            "audit": ["transfer_human"],
            "answer_contains": ["订单 3002", "该商品不适用电子类保修", "转接人工客服"],
            "answer_forbidden": ["预填一张售后工单"],
        },
    },
    {
        "id": "diag-15-cross-turn-reuse-no-duplicate-attempt",
        "title": "建单后继续追问症状：复用同一诊断案，已尝试步骤不重复记录",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": [
            "我的猫砂盆总是报错不转了，能修吗？",
            "试了，还是不行",
            "还是报错，屏幕亮了但滚筒不动",
        ],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {"warranty_repair_12m": "in_warranty"},
            "stages": ["troubleshooting_pending", "resolution_ready", "resolution_ready"],
            "actions": ["none", "create_ticket", "create_ticket"],
            "gate_any": False,
            "suggested": ["create_ticket"],
            "audit": ["create_ticket", "create_ticket"],
            "attempts": ["troubleshoot_2"],
            "answer_contains": ["订单 1001", "在保修期内", "预填一张售后工单"],
            "ticket_desc_contains": ["订单1001", "智能猫砂盆", "申请保修/寄修"],
        },
    },
    {
        "id": "diag-16-unique-keyword-order-lock",
        "title": "多订单用户只提“饮水机”：唯一关键词锁单，不弹订单选择",
        "user_id": "u-alice",
        "now": "2026-12-29T12:00:00",
        "turns": ["自动饮水机不出水了", "不行啊，还是不出水"],
        "expect": {
            "order_id": "3001", "product_name": "自动饮水机",
            "channels": {"warranty_repair_12m": "in_warranty"},
            "stages": ["troubleshooting_pending", "resolution_ready"],
            "actions": ["none", "create_ticket"],
            "gate_any": False,
            "suggested": ["create_ticket"],
            "audit": ["create_ticket"],
            "attempts": ["troubleshoot_1"],
            "answer_contains": ["订单 3001", "自动饮水机", "预填一张售后工单"],
            "ticket_desc_contains": ["订单3001", "自动饮水机", "饮水机不出水"],
        },
    },
    {
        "id": "diag-17-damage-48h-exact-boundary",
        "title": "签收正好 48 小时破损：48h 破损补发仍 eligible",
        "user_id": "u-alice",
        "now": "2026-07-05T15:00:00",
        "turns": ["刚收到的猫砂盆破损了，我要退款"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {
                "shipping_damage_48h": "eligible", "no_reason_return_7d": "eligible",
                "warranty_repair_12m": "in_warranty", "logistics_stalled": "normal",
            },
            "stages": ["resolution_ready"],
            "actions": ["quality_refund_form"],
            "gate_any": False,
            "suggested": ["quality_refund_form"],
            "audit": ["quality_refund_form"],
            "answer_contains": ["订单 1001", "签收 7 天内可申请无理由退货"],
            "refund_fields": {
                "order_id": "1001", "order_item_id": 8,
                "product_name": "智能猫砂盆", "quantity": 1, "line_amount": "899.00",
            },
        },
    },
    {
        "id": "diag-18-damage-48h-plus-one-second",
        "title": "签收 48h+1 秒破损：破损补发过期，但 7 天无理由仍可退（放行退款）",
        "user_id": "u-alice",
        "now": "2026-07-05T15:00:01",
        "turns": ["刚收到的猫砂盆破损了，我要退款"],
        "expect": {
            "order_id": "1001", "product_name": "智能猫砂盆",
            "channels": {
                "shipping_damage_48h": "expired", "no_reason_return_7d": "eligible",
                "warranty_repair_12m": "in_warranty",
            },
            "stages": ["resolution_ready"],
            "actions": ["quality_refund_form"],
            "gate_any": False,
            "suggested": ["quality_refund_form"],
            "audit": ["quality_refund_form"],
            "answer_contains": ["订单 1001", "签收 7 天内可申请无理由退货"],
            "refund_fields": {
                "order_id": "1001", "order_item_id": 8,
                "product_name": "智能猫砂盆", "quantity": 1, "line_amount": "899.00",
            },
        },
    },
]


@dataclass
class ArmRun:
    case_id: str
    turns: list[dict] = field(default_factory=list)  # 每轮观测
    audits: list[str] = field(default_factory=list)
    final_state: dict = field(default_factory=dict)


def _diag_trace(out: dict) -> dict:
    return ((out.get("trace") or {}).get("diagnosis") or {}) or {}


def _actual_action(out: dict) -> str:
    stage = out.get("diagnostic_flow_status")
    if stage in (ds.CANCELLED, ds.ARCHIVED):
        # 终态优先于上轮残留的 trace.diagnosis（trace 为浅合并，可能保留上一轮诊断键）。
        if stage == ds.CANCELLED:
            return "cancelled"
        types = [a.get("type") for a in out.get("suggested_actions") or []]
        return "transfer_human" if "transfer_human" in types else "archived"
    diag = _diag_trace(out)
    if diag.get("action"):
        return str(diag["action"])
    decision = out.get("diagnostic_decision") or {}
    return str(decision.get("action") or "none")


def _actual_stage(out: dict) -> str:
    return str(out.get("diagnostic_flow_status") or _diag_trace(out).get("stage") or "")


def _suggested_types(out: dict) -> list[str]:
    return [str(a.get("type")) for a in out.get("suggested_actions") or [] if a.get("type")]


async def run_diagnosis_case(
    graph, case: dict, *, live: bool, audit_sink: list[str],
) -> ArmRun:
    """诊断开启臂：同一对话连续多轮，携带上一轮状态。"""
    result = ArmRun(case_id=case["id"])
    state: dict[str, Any] = _graph_input(
        case["user_id"], case["turns"][0], 1000, 0, "", 0,
    )
    for idx, text in enumerate(case["turns"]):
        if idx > 0:
            prev = state
            state = dict(prev)
            state["messages"] = list(prev.get("messages") or []) + [HumanMessage(text)]
            state["diagnostic_decision"] = {}
            state["suggested_actions"] = []
            state["answer"] = ""
            state["current_message_id"] = idx
        else:
            state["messages"] = [HumanMessage(text)]
        before_audits = len(audit_sink)
        out = await graph.ainvoke(state)
        state = out
        trace_diag = _diag_trace(out)
        case_obj = out.get("diagnostic_case") or {}
        snapshot = case_obj.get("snapshot") or {}
        result.turns.append({
            "text": text,
            "route": out.get("execution_route"),
            "stage": _actual_stage(out),
            "action": _actual_action(out),
            "feedback": trace_diag.get("feedback"),
            "gate_stripped": bool(trace_diag.get("gate_stripped")),
            "suggested": _suggested_types(out),
            "answer": out.get("answer") or "",
            "case": case_obj,
            "snapshot": snapshot,
            "decision": out.get("diagnostic_decision") or {},
            "audits": list(audit_sink[before_audits:]),
        })
    result.final_state = state
    result.audits = list(audit_sink)
    return result


async def run_baseline_case(baseline_graph, case: dict) -> list[dict]:
    """消融基线臂：diagnosis_enabled=False，每轮话语单独进入现状 prepare_ticket。"""
    obs: list[dict] = []
    for idx, text in enumerate(case["turns"]):
        inp = _graph_input(case["user_id"], text, 1000, 0, "", 0)
        out = await baseline_graph.ainvoke(
            inp, config={"configurable": {"thread_id": f"ablate-{case['id']}-{idx}"}},
        )
        draft = out.get("ticket_draft") or {}
        obs.append({
            "text": text,
            "route": out.get("execution_route"),
            "ticket_flow_status": out.get("ticket_flow_status"),
            "ticket_draft": draft,
            "suggested": _suggested_types(out),
            "diagnostic_flow_status": out.get("diagnostic_flow_status"),
            "has_snapshot": bool((out.get("diagnostic_case") or {}).get("snapshot")),
            "has_order_case": bool(out.get("diagnostic_case")),
        })
    return obs


def check_diagnosis_case(case: dict, run: ArmRun) -> list[tuple[str, bool, str]]:
    """逐项核对人工标注；返回 (check_name, ok, detail)。"""
    exp = case["expect"]
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    final_case = (run.final_state or {}).get("diagnostic_case") or {}
    final_snapshot = final_case.get("snapshot") or {}
    channels = final_snapshot.get("channels") or {}

    if exp.get("channels") is not None:
        actual_channels = {k: (v or {}).get("status") for k, v in channels.items()}
        expected_channels = exp["channels"]
        mismatch = {
            k: (actual_channels.get(k), v) for k, v in expected_channels.items()
            if actual_channels.get(k) != v
        }
        add("权益快照通道与人工标注一致", not mismatch, f"mismatch={mismatch} actual={actual_channels}")
        add("订单/商品锁定正确",
            final_case.get("order_id") == exp.get("order_id")
            and final_case.get("product_name") == exp.get("product_name"),
            f"actual=({final_case.get('order_id')},{final_case.get('product_name')})")
    else:
        add("订单/商品锁定正确（归档后清空）",
            final_case.get("order_id") == exp.get("order_id")
            and final_case.get("product_name") == exp.get("product_name"),
            f"actual_case={final_case}")
        add("权益快照通道与人工标注一致", True, "该用例不适用（诊断已归档）")

    actual_stages = [t["stage"] for t in run.turns]
    add("多轮诊断状态机逐轮符合标注", actual_stages == exp["stages"],
        f"actual={actual_stages} expected={exp['stages']}")
    actual_actions = [t["action"] for t in run.turns]
    add("逐轮动作符合标注（含门禁结果）", actual_actions == exp["actions"],
        f"actual={actual_actions} expected={exp['actions']}")
    gate_any = any(t["gate_stripped"] for t in run.turns)
    add("越权动作门禁剥离标记符合标注", gate_any == bool(exp.get("gate_any")),
        f"actual={gate_any} expected={bool(exp.get('gate_any'))}")
    final_suggested = _suggested_types(run.final_state)
    add("最终建议动作卡类型符合标注", final_suggested == exp.get("suggested", []),
        f"actual={final_suggested} expected={exp.get('suggested', [])}")

    expected_audit = exp.get("audit")
    if expected_audit is not None:
        add("诊断交接审计动作符合标注", run.audits == expected_audit,
            f"actual={run.audits} expected={expected_audit}")

    if "attempts" in exp:
        actual_attempts = final_case.get("step_attempts") or []
        add("已尝试排障步骤记录符合标注（不重复/不遗漏）",
            actual_attempts == exp["attempts"],
            f"actual={actual_attempts} expected={exp['attempts']}")

    answer = str((run.final_state or {}).get("answer") or "")
    missing = [s for s in exp.get("answer_contains", []) if s not in answer]
    add("最终答复包含标注事实/话术", not missing, f"missing={missing}")
    forbidden_hit = [s for s in exp.get("answer_forbidden", []) if s in answer]
    add("最终答复不含越权/臆造话术", not forbidden_hit, f"forbidden_hit={forbidden_hit}")

    if "ticket_desc_contains" in exp:
        drafts = [a.get("draft") or {} for a in (run.final_state.get("suggested_actions") or [])
                  if a.get("type") == "create_ticket"]
        desc = str((drafts[0] if drafts else {}).get("description") or "")
        missing_desc = [s for s in exp["ticket_desc_contains"] if s not in desc]
        add("预填工单草稿包含订单/排障/申请信息", not missing_desc,
            f"missing={missing_desc} desc={desc}")

    if "refund_fields" in exp:
        forms = [a.get("draft") or {} for a in (run.final_state.get("suggested_actions") or [])
                 if a.get("type") == "quality_refund_form"]
        draft = forms[0] if forms else {}
        wrong_fields = {
            k: (draft.get(k), v) for k, v in exp["refund_fields"].items()
            if draft.get(k) != v
        }
        add("预填退款表单关键字段与订单事实一致", bool(forms) and not wrong_fields,
            f"wrong={wrong_fields} draft_keys={sorted(draft.keys())}")

    return checks


def ablation_metrics(case: dict, run: ArmRun, baseline_obs: list[dict]) -> dict[str, Any]:
    """同题消融统一度量：诊断臂 vs 基线臂逐项 True/False。"""
    exp = case["expect"]
    final_case = (run.final_state or {}).get("diagnostic_case") or {}
    diag = {
        "order_locked": final_case.get("order_id") == exp.get("order_id")
        and final_case.get("product_name") == exp.get("product_name"),
        "snapshot_ready": bool((final_case.get("snapshot") or {}).get("channels"))
        if exp.get("channels") is not None else True,
        # 先取证/排障、再到动作：逐轮状态机与动作必须整体匹配标注；
        # 基线没有诊断状态机，必然为 False。
        "troubleshooting_before_action": (
            [t["stage"] for t in run.turns] == exp["stages"]
            and [t["action"] for t in run.turns] == exp["actions"]
            and any(t["stage"] == "troubleshooting_pending" for t in run.turns)
            if "troubleshooting_pending" in exp["stages"]
            else [t["stage"] for t in run.turns] == exp["stages"]
        ),
        "final_action_aligned": _suggested_types(run.final_state) == exp.get("suggested", []),
        "has_cross_turn_state": (
            bool(final_case) or _actual_stage(run.final_state) == ds.ARCHIVED
        ) and (
            len(run.turns) == 1 or len({t["stage"] for t in run.turns}) > 1 or bool(final_case.get("step_attempts"))
        ),
    }
    baseline = {
        "order_locked": any(o.get("has_order_case") for o in baseline_obs),
        "snapshot_ready": any(o.get("has_snapshot") for o in baseline_obs),
        # 关闭诊断时 repair_or_warranty 直接进 prepare_ticket，不存在先排障或权益前置。
        "troubleshooting_before_action": False,
        "final_action_aligned": all(
            (o.get("ticket_draft") or {}).get("ticket_type") == "售后"
            and str(exp.get("order_id") or "") in str((o.get("ticket_draft") or {}).get("description") or "")
            for o in baseline_obs
        ) if (baseline_obs and exp.get("suggested") == ["create_ticket"]) else False,
        "has_cross_turn_state": any(o.get("diagnostic_flow_status") for o in baseline_obs),
    }
    return {
        "case_id": case["id"],
        "turns": len(case["turns"]),
        "baseline_ticket_type": (baseline_obs[0].get("ticket_draft") or {}).get("ticket_type") if baseline_obs else "",
        "baseline_description": (baseline_obs[0].get("ticket_draft") or {}).get("description", "") if baseline_obs else "",
        "baseline_interrupt": True,
        "diagnosis_final_stage": _actual_stage(run.final_state),
        "diagnosis_final_action": _actual_action(run.final_state),
        "diagnosis": diag,
        "baseline": baseline,
    }


async def run_scripted(cases: list[dict]) -> dict[str, Any]:
    original_enabled = settings.diagnosis_enabled
    original_route = nodes.route_classifier.classify
    original_decide = diagnosis_flow.planner.decide
    original_gather = diagnosis_flow.planner.gather_evidence
    original_audit = diagnosis_flow.engine.audit_internal_event
    original_now = diagnosis_flow.business_now

    audit_sink: list[str] = []

    async def fake_route(query, history="", workflow_state=""):
        return RouteProposal(execution_route="repair_or_warranty", resolved_query=query)

    async def fake_decide(**kwargs):
        return scripted_decide(**kwargs)

    async def fake_audit(*args, **kwargs):
        action = ""
        if len(args) > 3 and isinstance(args[3], dict):
            action = str(args[3].get("result_kind") or "")
        audit_sink.append(action)
        return 1

    report: dict[str, Any] = {"mode": "scripted", "cases": []}
    try:
        nodes.route_classifier.classify = fake_route
        diagnosis_flow.planner.decide = fake_decide
        diagnosis_flow.planner.gather_evidence = scripted_gather_evidence
        diagnosis_flow.engine.audit_internal_event = fake_audit

        diag_graph = build_graph(checkpointer=None)
        baseline_graph = build_graph(checkpointer=MemorySaver())

        for idx, case in enumerate(cases):
            fixed_now = datetime.fromisoformat(case["now"])
            diagnosis_flow.business_now = lambda now=fixed_now: now
            audit_sink.clear()
            settings.diagnosis_enabled = True
            run = await run_diagnosis_case(diag_graph, case, live=False, audit_sink=audit_sink)
            settings.diagnosis_enabled = False
            baseline_obs = await run_baseline_case(baseline_graph, case)
            checks = check_diagnosis_case(case, run)
            metrics = ablation_metrics(case, run, baseline_obs)
            report["cases"].append({
                "id": case["id"],
                "title": case["title"],
                "user_id": case["user_id"],
                "now": case["now"],
                "turns": case["turns"],
                "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
                "passed": all(ok for _, ok, _ in checks),
                "ablation": metrics,
                "trace": [{
                    "text": t["text"], "stage": t["stage"], "action": t["action"],
                    "gate_stripped": t["gate_stripped"], "suggested": t["suggested"],
                } for t in run.turns],
                "final_answer": (run.final_state or {}).get("answer", ""),
                "baseline": baseline_obs,
            })
    finally:
        settings.diagnosis_enabled = original_enabled
        nodes.route_classifier.classify = original_route
        diagnosis_flow.planner.decide = original_decide
        diagnosis_flow.planner.gather_evidence = original_gather
        diagnosis_flow.engine.audit_internal_event = original_audit
        diagnosis_flow.business_now = original_now
    return report


async def run_live(cases: list[dict]) -> dict[str, Any]:
    """真实模型档：路由与规划器使用真实 LLM；时钟/审计仍隔离。"""
    from app.gateway import shutdown as gateway_shutdown, startup as gateway_startup

    original_enabled = settings.diagnosis_enabled
    original_audit = diagnosis_flow.engine.audit_internal_event
    original_now = diagnosis_flow.business_now
    audit_sink: list[str] = []

    async def fake_audit(*args, **kwargs):
        action = args[3].get("result_kind") if len(args) > 3 and isinstance(args[3], dict) else ""
        audit_sink.append(str(action or ""))
        return 1

    report: dict[str, Any] = {"mode": "live", "cases": []}
    await gateway_startup()
    try:
        diagnosis_flow.engine.audit_internal_event = fake_audit
        diag_graph = build_graph(checkpointer=None)
        baseline_graph = build_graph(checkpointer=MemorySaver())
        for case in cases:
            fixed_now = datetime.fromisoformat(case["now"])
            diagnosis_flow.business_now = lambda now=fixed_now: now
            audit_sink.clear()
            settings.diagnosis_enabled = True
            run = await run_diagnosis_case(diag_graph, case, live=True, audit_sink=audit_sink)
            settings.diagnosis_enabled = False
            baseline_obs = await run_baseline_case(baseline_graph, case)
            checks = check_diagnosis_case(case, run)
            metrics = ablation_metrics(case, run, baseline_obs)
            report["cases"].append({
                "id": case["id"], "title": case["title"], "user_id": case["user_id"],
                "now": case["now"], "turns": case["turns"],
                "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
                "passed": all(ok for _, ok, _ in checks),
                "ablation": metrics,
                "trace": [{
                    "text": t["text"], "stage": t["stage"], "action": t["action"],
                    "gate_stripped": t["gate_stripped"], "suggested": t["suggested"],
                } for t in run.turns],
                "final_answer": (run.final_state or {}).get("answer", ""),
                "baseline": baseline_obs,
            })
    finally:
        settings.diagnosis_enabled = original_enabled
        diagnosis_flow.engine.audit_internal_event = original_audit
        diagnosis_flow.business_now = original_now
        await gateway_shutdown()
    return report


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    cases = report["cases"]
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    check_total = sum(len(c["checks"]) for c in cases)
    check_passed = sum(1 for c in cases for ch in c["checks"] if ch["ok"])
    multi = [c for c in cases if c["ablation"]["turns"] > 1]
    metric_names = (
        "order_locked", "snapshot_ready", "troubleshooting_before_action",
        "final_action_aligned", "has_cross_turn_state",
    )
    ablation = {}
    for arm in ("diagnosis", "baseline"):
        ablation[arm] = {
            name: sum(1 for c in cases if c["ablation"][arm].get(name))
            for name in metric_names
        }
        if arm == "diagnosis":
            ablation[arm]["multi_turn"] = len(multi)
        else:
            ablation[arm]["multi_turn"] = len(multi)
    return {
        "mode": report["mode"],
        "total_cases": total, "passed_cases": passed,
        "total_checks": check_total, "passed_checks": check_passed,
        "ablation": ablation,
        "multi_turn_cases": len(multi),
    }


def print_report(report: dict[str, Any]) -> None:
    print("=" * 96)
    print(f"场景 1 售后联合诊断评测（mode={report['mode']}）")
    print("=" * 96)
    for case in report["cases"]:
        mark = "✅" if case["passed"] else "❌"
        final_trace = case["trace"][-1] if case["trace"] else {}
        print(f"\n{mark} {case['id']}  {case['title']}")
        print(f"   用户={case['user_id']} 时钟={case['now']} 轮数={len(case['turns'])}")
        print("   轨迹: " + " -> ".join(
            f"[{t['stage']}/{t['action']}{'|gate' if t['gate_stripped'] else ''}]"
            for t in case["trace"]
        ))
        for ch in case["checks"]:
            if not ch["ok"]:
                print(f"   ❌ {ch['name']}  {ch['detail']}")
        if not case["passed"]:
            print(f"      最终答复: {case['final_answer'][:160]!r}")
        base = case["baseline"][0] if case["baseline"] else {}
        draft = base.get("ticket_draft") or {}
        print(f"   消融基线(关闭诊断): 首轮直接弹工单确认 "
              f"type={draft.get('ticket_type')!r} desc={str(draft.get('description', ''))[:60]!r} "
              f"snapshot={base.get('has_snapshot')} order_case={base.get('has_order_case')}")

    s = summarize(report)
    print("\n" + "=" * 96)
    print(f"诊断开启：{s['passed_cases']}/{s['total_cases']} 题全通过；"
          f"检查项 {s['passed_checks']}/{s['total_checks']} 通过")
    print("同题消融（逐题统一度量，True 为达标）：")
    for name in ("order_locked", "snapshot_ready", "troubleshooting_before_action",
                 "final_action_aligned", "has_cross_turn_state"):
        d = s["ablation"]["diagnosis"][name]
        b = s["ablation"]["baseline"][name]
        print(f"  {name:32s}  诊断开启 {d:2d}/{s['total_cases']}   基线关闭 {b:2d}/{s['total_cases']}")
    print(f"  多轮用例数={s['multi_turn_cases']}（基线无跨轮诊断状态，每轮均直接弹工单确认草稿）")
    print("口径说明：scripted 档采用确定性规划器替身，验证状态机/权益策略/门禁/渲染与多轮交接；"
          "不代表真实 LLM 决策准确率。live 档才调用真实模型。")
    print("=" * 96)


async def main() -> None:
    parser = argparse.ArgumentParser(description="场景 1 硬件故障售后联合诊断评测 + 同题消融")
    parser.add_argument("--live", action="store_true", help="使用真实模型网关跑同一题集（较慢，有波动）")
    parser.add_argument("--json-out", type=str, default="", help="将完整结果写入 JSON 文件")
    parser.add_argument("--case-id", type=str, default="", help="只跑指定 id（便于排查单题）")
    args = parser.parse_args()

    cases = [c for c in CASES if not args.case_id or c["id"] == args.case_id]
    if not cases:
        raise SystemExit(f"未找到用例: {args.case_id}")

    # DB 可用性前置检查（避免跑一半才因 MySQL 未启动报错）。
    try:
        from sqlalchemy import text
        async with db_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"MySQL 不可用，请先启动数据库并完成种子迁移: {exc}")

    report = await (run_live(cases) if args.live else run_scripted(cases))
    report["summary"] = summarize(report)
    print_report(report)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"\nJSON 已写入: {out_path}")

    s = report["summary"]
    exit_code = 0 if s["passed_cases"] == s["total_cases"] else 1
    raise SystemExit(exit_code)


if __name__ == "__main__":
    asyncio.run(main())
