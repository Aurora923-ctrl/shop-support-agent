"""多 Agent 协作契约（Pydantic 强类型约束）。

设计原则（借鉴 DeerFlow Report Contract + 电商风控边界）：
- 领域专家严格只读，写操作只能通过白名单 ActionProposal 上报；
- verifiable_handles 与 raw_handles_ledger 分离，由代码层 verifier 验真；
- 每个子任务带独立的 status / stop_reason / elapsed_ms，支持部分降级与可观测审计。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DomainName = Literal[
    "order_logistics",
    "aftersales_diagnosis",
    "presales",
    "knowledge",
]

DOMAIN_LABELS: dict[str, str] = {
    "order_logistics": "订单与物流核查",
    "aftersales_diagnosis": "售后诊断与权益核验",
    "presales": "售前商品筛选推荐",
    "knowledge": "平台政策与知识核查",
}

DOMAIN_TO_SINGLE_ROUTE: dict[str, str] = {
    "order_logistics": "order_status_lookup",
    "aftersales_diagnosis": "repair_or_warranty",
    "presales": "product_recommendation",
    "knowledge": "policy_search",
}


class SubTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default="", max_length=32)
    domain: DomainName
    sub_query: str = Field(min_length=1, max_length=300)
    entities: dict = Field(default_factory=dict)


class ActionProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "transfer_human",
        "create_ticket",
        "quality_refund_form",
        "add_to_cart",
        "select_order",
    ]
    label: str = Field(default="", max_length=80)
    payload: dict = Field(default_factory=dict)


class SpecialistReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    domain: DomainName
    status: Literal["ok", "partial", "timeout", "insufficient_evidence", "error"]
    summary_facts: list[str] = Field(default_factory=list)
    verifiable_handles: list[str] = Field(default_factory=list)
    raw_handles_ledger: list[str] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    presales_candidates: list[dict] = Field(default_factory=list)
    action_proposals: list[ActionProposal] = Field(default_factory=list)
    elapsed_ms: int = 0
    stop_reason: str = ""


class VerificationVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    unverified_handles: list[str] = Field(default_factory=list)
    stripped_proposals: int = 0
    reason: str = ""
