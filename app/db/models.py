from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger, Boolean, DateTime, Enum, ForeignKey, Index, Integer, JSON, Numeric, String,
    Text, UniqueConstraint, func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(Enum("customer", "admin", "support"))
    is_active: Mapped[bool] = mapped_column(Boolean, server_default="1")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"))
    status: Mapped[str] = mapped_column(
        Enum("进行中", "已转人工", "已结束"), server_default="进行中"
    )
    control_mode: Mapped[str] = mapped_column(
        Enum("bot", "queued", "human", "closed"), server_default="bot", nullable=False
    )
    control_version: Mapped[int] = mapped_column(BigInteger, server_default="0", nullable=False)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)               # 唯一滚动摘要
    summary_upto_msg_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # 摘要覆盖到的消息 id
    layer1_from_msg_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # 层1(原文)起点,此 id 之前渲染成半压形态
    ltm_extracted_upto_msg_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # 长期记忆增量抽取水位线
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id")
    )
    role: Mapped[str] = mapped_column(Enum("user", "assistant", "tool"))
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_partial: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    sender_type: Mapped[str] = mapped_column(
        Enum("customer", "agent", "human", "system"), server_default="customer", nullable=False
    )
    sender_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    client_message_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    payload_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_calls: Mapped[list | None] = mapped_column(JSON, nullable=True)
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    __table_args__ = (
        Index("idx_messages_conversation_id_id", "conversation_id", "id"),
        UniqueConstraint(
            "conversation_id", "sender_user_id", "client_message_id",
            name="uk_messages_client_message",
        ),
    )


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uk_tickets_idempotency_key"),
    )

    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id")
    )
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    description: Mapped[str] = mapped_column(Text)
    ticket_type: Mapped[str] = mapped_column(Enum("售后", "投诉", "咨询", "退款"))
    material_snapshot: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    payload_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        Enum("待处理", "已处理"), server_default="待处理"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class HandoffTask(Base):
    __tablename__ = "handoff_tasks"
    __table_args__ = (
        UniqueConstraint("conversation_id", name="uk_handoff_tasks_conversation"),
        Index("idx_handoff_tasks_status_requested", "status", "requested_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), nullable=False
    )
    customer_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), nullable=False)
    status: Mapped[str] = mapped_column(
        Enum("queued", "assigned", "resolved", "closed_unresolved", "cancelled"),
        server_default="queued", nullable=False,
    )
    version: Mapped[int] = mapped_column(BigInteger, server_default="0", nullable=False)
    reason_code: Mapped[str] = mapped_column(String(64), nullable=False)
    origin_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    assignee_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    requested_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    failure_audit_refs: Mapped[list | None] = mapped_column(JSON, nullable=True)
    context_sources: Mapped[list | None] = mapped_column(JSON, nullable=True)
    context_upto_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    context_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_status: Mapped[str] = mapped_column(
        Enum("missing", "ready", "failed"), server_default="missing", nullable=False
    )
    summary_generation_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary_upto_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    summary_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    summary_prompt_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary_error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    resolution_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    resolution_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    close_payload_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)


class HandoffAudit(Base):
    __tablename__ = "handoff_audits"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    handoff_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("handoff_tasks.id"), nullable=False, index=True
    )
    actor_type: Mapped[str] = mapped_column(String(16), nullable=False)
    actor_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    from_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    to_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class RefundAuthorization(Base):
    __tablename__ = "refund_authorizations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"))
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"))
    order_id: Mapped[str] = mapped_column(String(32))
    case_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    purpose: Mapped[str | None] = mapped_column(String(16), nullable=True)
    decision_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class RefundEvidence(Base):
    __tablename__ = "refund_evidence"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"))
    conversation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"))
    order_id: Mapped[str] = mapped_column(String(32), ForeignKey("orders.order_id"))
    case_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    storage_path: Mapped[str] = mapped_column(String(512))
    media_type: Mapped[str] = mapped_column(String(128))
    byte_size: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(String(255))
    questions: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_key_clause: Mapped[int] = mapped_column(Integer, server_default="0")
    prev_chunk_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    next_chunk_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    vector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vectorize_status: Mapped[str] = mapped_column(
        Enum("pending", "done"), server_default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class QaExtractionStaging(Base):
    __tablename__ = "qa_extraction_staging"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    batch_no: Mapped[str] = mapped_column(String(64))
    source_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        # kept 是「去重保留、等人审」,不是「已入库」;入库只走 /api/kb/staging/approve
        Enum("extracted", "kept", "discarded", "approved", "rejected"),
        server_default="extracted",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ToolAuditLog(Base):
    __tablename__ = "tool_audit_logs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # 不挂 FK:审计不能被引用约束拦
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_name: Mapped[str] = mapped_column(String(128))
    tool_source: Mapped[str] = mapped_column(Enum("builtin", "mcp"))
    mcp_server: Mapped[str | None] = mapped_column(String(64), nullable=True)
    arguments: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        Enum("成功", "失败", "超时", "校验拦下", "权限拒绝", "规则拒绝"))
    error_message: Mapped[str | None] = mapped_column(String(512), nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, server_default="0")
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class LowConfidenceQuestion(Base):
    __tablename__ = "low_confidence_questions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(BigInteger, ForeignKey("conversations.id"), nullable=True)
    raw_question: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Enum(
        "retrieval_low_conf",
        "self_check",
        "user_feedback",
        "milvus_unavailable",
        "presales_no_candidate",
        "presales_query_rejected",
    ))
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # 落池时召回快照。none_as_null=True:Python None 存 SQL NULL 而非 JSON null
    # (默认 False 会把 None 写成 JSON 'null',IS NOT NULL 判真、语义全乱,实测踩坑)
    retrieved_chunks: Mapped[list | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    matched_review_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("review_queue.id"), nullable=True)               # 查重归并落点
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ReviewQueue(Base):
    """飞轮待审队列:一行 = 一个去重后的知识缺口;查重命中累加 occurrence_count 不新建行。"""
    __tablename__ = "review_queue"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    normalized_question: Mapped[str] = mapped_column(String(512))
    ai_suggested_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    occurrence_count: Mapped[int] = mapped_column(Integer, server_default="1")
    review_status: Mapped[str] = mapped_column(Enum("待审", "通过", "驳回"), server_default="待审")
    approved_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class EvalRun(Base):
    """自动化评估流水线:一行 = 一轮评估;metrics JSON 收各指标,按时间连成趋势。"""
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    triggered_by: Mapped[str] = mapped_column(Enum("定时", "手动"), server_default="定时")
    dataset_size: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaithCase(Base):
    """编造个案台账:一题一行,跨轮累计。

    报告每跑一次就被覆盖,个案和它的处置状态得有地方长期待着。同一题再次被判编造只更新
    这一行(seen_count+1);已解决的题重新被判出来会退回「未解决」——那是复发。
    citations 是这一轮喂给模型的 Top-K 证据全集(答案里的角标 [n] 即其序号),追溯时要能
    看到当时喂了什么、以及答案实际只引用了其中哪几条。
    """
    __tablename__ = "faith_cases"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16), unique=True)
    bucket: Mapped[str] = mapped_column(String(24))
    query: Mapped[str] = mapped_column(String(512))
    strategy: Mapped[str] = mapped_column(String(24), server_default="hybrid_rerank")
    answer: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    citations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    judge_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        Enum("未解决", "已解决", "无需解决"), server_default="未解决")
    seen_count: Mapped[int] = mapped_column(Integer, server_default="1")
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    resolution: Mapped[str | None] = mapped_column(String(300), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class TopicClassification(Base):
    """主题分类结果:旁路批量归类,一行 = 一条问题的一次归类;labels 存命中类目名数组。"""
    __tablename__ = "topic_classifications"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    question_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("low_confidence_questions.id"))
    labels: Mapped[list] = mapped_column(JSON)
    classified_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


# ============================================================
# 电商交易域:取代 random mock,工具改走真实仓储查询
# ============================================================

class Product(Base):
    __tablename__ = "products"

    product_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    spec: Mapped[str] = mapped_column(String(64))
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    warranty_months: Mapped[int] = mapped_column(Integer, server_default="0")
    is_custom: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    is_fresh: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="0")
    no_no_reason_return: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="0")
    policy_attributes_verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ProductCategory(Base):
    """售前可筛选类目；MySQL 商品目录的关系化字段。"""
    __tablename__ = "product_categories"

    product_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("products.product_id", ondelete="CASCADE"), primary_key=True)
    category: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)


class ProductFeature(Base):
    """经目录数据明确记录的商品功能。"""
    __tablename__ = "product_features"

    product_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("products.product_id", ondelete="CASCADE"), primary_key=True)
    feature: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)


class ProductNumericSpec(Base):
    """可比较、可筛选的数值规格；不把展示用 spec 文本当结构化事实。"""
    __tablename__ = "product_numeric_specs"

    product_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("products.product_id", ondelete="CASCADE"), primary_key=True)
    spec_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[float] = mapped_column(Numeric(12, 3), nullable=False)


class Inventory(Base):
    __tablename__ = "inventory"

    product_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("products.product_id"), primary_key=True)
    stock: Mapped[int] = mapped_column(Integer, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now())


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(
        Enum("待付款", "已付款", "已发货", "已签收"))
    total_amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    tracking_no: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now())


class OrderItem(Base):
    __tablename__ = "order_items"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True)
    order_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("orders.order_id"), index=True)
    product_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("products.product_id"), index=True)
    product_name_snapshot: Mapped[str] = mapped_column(String(128))
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    quantity: Mapped[int] = mapped_column(Integer)


class LogisticsEvent(Base):
    __tablename__ = "logistics_events"
    __table_args__ = (
        UniqueConstraint("tracking_no", "seq", name="uk_logistics_tracking_seq"),
    )

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True)
    tracking_no: Mapped[str] = mapped_column(String(32), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    status_code: Mapped[str] = mapped_column(
        Enum("PICKED_UP", "IN_TRANSIT", "DELIVERING", "DELIVERED"))
    city: Mapped[str] = mapped_column(String(64))
    event_desc: Mapped[str] = mapped_column(String(255))
    event_time: Mapped[datetime] = mapped_column(DateTime)


class RefundCase(Base):
    __tablename__ = "refund_cases"

    case_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"))
    conversation_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("conversations.id"))
    order_id: Mapped[str] = mapped_column(String(32), ForeignKey("orders.order_id"))
    order_item_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("order_items.id"), index=True)
    # NULL releases a rejected/cancelled case; completed refunds keep the slot.
    active_order_item_id: Mapped[int | None] = mapped_column(BigInteger, unique=True, nullable=True)
    case_idempotency_key: Mapped[str] = mapped_column(String(128), unique=True)
    reason_code: Mapped[str] = mapped_column(String(64), default="quality_issue")
    description: Mapped[str] = mapped_column(String(1000))
    claimed_amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    approved_amount: Mapped[Decimal | None] = mapped_column(Numeric(10, 2), nullable=True)
    quantity: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32))
    current_decision_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_ticket_no: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("tickets.ticket_no"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class RefundFactSnapshot(Base):
    __tablename__ = "refund_fact_snapshots"

    snapshot_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(64), ForeignKey("refund_cases.case_id"), index=True)
    facts: Mapped[dict] = mapped_column(JSON)
    captured_at: Mapped[datetime] = mapped_column(DateTime)


class RefundDecisionRecord(Base):
    """Persistence object; RefundDecision remains the legacy rule result enum."""
    __tablename__ = "refund_decisions"

    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(64), ForeignKey("refund_cases.case_id"), index=True)
    snapshot_id: Mapped[str] = mapped_column(String(64), ForeignKey("refund_fact_snapshots.snapshot_id"))
    decision: Mapped[str] = mapped_column(String(32))
    reason_code: Mapped[str] = mapped_column(String(64))
    policy_version: Mapped[str] = mapped_column(String(64))
    policy: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class RefundStateTransition(Base):
    __tablename__ = "refund_state_transitions"

    transition_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(64), ForeignKey("refund_cases.case_id"), index=True)
    from_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    to_status: Mapped[str] = mapped_column(String(32))
    reason_code: Mapped[str] = mapped_column(String(1000))
    operator_type: Mapped[str] = mapped_column(String(16))
    operator_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    decision_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class RefundOperation(Base):
    __tablename__ = "refund_operations"

    operation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    case_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("refund_cases.case_id"), unique=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True)
    request_payload_hash: Mapped[str] = mapped_column(String(64))
    request_payload: Mapped[dict] = mapped_column(JSON)
    provider: Mapped[str] = mapped_column(String(32), default="mock_refund_platform")
    status: Mapped[str] = mapped_column(String(16))
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class MockRefundReceipt(Base):
    """Durable simulator ledger, committed independently of application state."""
    __tablename__ = "mock_refund_receipts"

    idempotency_key: Mapped[str] = mapped_column(String(128), primary_key=True)
    payload_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


# ============================================================
# 售前导购：意向单（购物车草稿），不创建订单、不扣库存、不接支付
# ============================================================

class CartDraft(Base):
    __tablename__ = "cart_drafts"
    __table_args__ = (
        UniqueConstraint("cart_no", name="uk_cart_drafts_cart_no"),
        UniqueConstraint("idempotency_key", name="uk_cart_drafts_idempotency_key"),
    )

    cart_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    cart_no: Mapped[str] = mapped_column(String(32))
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), index=True)
    conversation_id: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(
        Enum("draft", "confirmed", "abandoned"), server_default="draft", nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128))
    total_amount: Mapped[Decimal] = mapped_column(Numeric(10, 2), server_default="0.00")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now())


class CartItem(Base):
    __tablename__ = "cart_items"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    cart_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("cart_drafts.cart_id"), index=True)
    product_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("products.product_id"), index=True)
    product_name_snapshot: Mapped[str] = mapped_column(String(128))
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    quantity: Mapped[int] = mapped_column(Integer, server_default="1")


# ============================================================
# 跨会话长期记忆：用户画像偏好 + 情节记忆台账
# ============================================================

class UserMemoryProfile(Base):
    __tablename__ = "user_memory_profiles"
    __table_args__ = (
        Index("idx_ump_user_status_updated", "user_id", "status", "updated_at"),
        Index("idx_ump_user_cat_key_status", "user_id", "category", "memory_key", "status"),
        UniqueConstraint("user_id", "content_hash", name="uk_ump_user_hash"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), nullable=False)
    category: Mapped[str] = mapped_column(
        Enum("shopping_preference", "device_context", "service_preference", "constraint"),
        nullable=False,
    )
    memory_key: Mapped[str] = mapped_column(String(64), nullable=False)
    memory_value: Mapped[str] = mapped_column(String(512), nullable=False)
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), server_default="0.800", nullable=False)
    status: Mapped[str] = mapped_column(
        Enum("active", "superseded", "invalidated"), server_default="active", nullable=False,
    )
    superseded_by: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    source_conversation_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, server_default="1", nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class UserMemoryEpisode(Base):
    __tablename__ = "user_memory_episodes"
    __table_args__ = (
        Index("idx_ume_user_status_created", "user_id", "status", "created_at"),
        Index("idx_ume_vectorized", "vectorized"),
        UniqueConstraint("user_id", "content_hash", name="uk_ume_user_hash"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), nullable=False)
    conversation_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    episode_type: Mapped[str] = mapped_column(
        Enum("aftersales", "complaint", "presales", "preference_event"), nullable=False,
    )
    summary: Mapped[str] = mapped_column(String(1024), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(
        Enum("active", "invalidated"), server_default="active", nullable=False,
    )
    vectorized: Mapped[str] = mapped_column(
        Enum("pending", "done", "failed"), server_default="pending", nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )
