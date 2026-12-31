from typing import Literal

from pydantic import BaseModel, Field


class HandoffCreateRequest(BaseModel):
    reason_code: Literal[
        "user_request", "tool_failure", "low_confidence", "refund_case_support"
    ] = "user_request"
    audit_id: int | None = Field(default=None, ge=1)


class HandoffCancelRequest(BaseModel):
    expected_version: int = Field(ge=0)


class SupportClaimRequest(BaseModel):
    expected_version: int = Field(ge=0)


class SupportMessageRequest(BaseModel):
    client_message_id: str = Field(min_length=1, max_length=128)
    content: str = Field(min_length=1, max_length=10000)
    expected_version: int = Field(ge=0)


class HandoffCloseRequest(BaseModel):
    resolution_code: Literal["resolved", "unresolved", "customer_unresponsive"]
    resolution_note: str = Field(min_length=1, max_length=5000)
    expected_version: int = Field(ge=0)


class HandoffView(BaseModel):
    id: int
    conversation_id: int
    customer_id: str
    status: str
    version: int
    control_mode: str
    control_version: int
    reason_code: str
    assignee_id: str | None = None
    requested_at: str | None = None
    claimed_at: str | None = None
    closed_at: str | None = None
    summary_status: str
    context_summary: str | None = None
    failure_audit_refs: list[str] = []
    context_sources: list[str] = Field(default_factory=list)
    context_upto_message_id: int | None = None
    summary_generation_id: str | None = None
    summary_upto_message_id: int | None = None
    summary_error_code: str | None = None


class HandoffMessageView(BaseModel):
    id: int
    role: str
    sender_type: str
    sender_user_id: str | None = None
    content: str
    is_partial: bool
    created_at: str | None = None


class HandoffSummaryView(BaseModel):
    summary_status: str
    generation_id: str | None = None
    context_summary: str | None = None
    context_sources: list[str] = []
    context_upto_message_id: int | None = None

