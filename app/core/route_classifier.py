"""Single-call, context-aware execution-route proposal for the conversation entrypoint."""
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agents.schemas import SubTask
from app.core import llm
from app.core.execution_routes import ExecutionRoute
from app.core.prompts import ROUTE_CLASSIFIER_PROMPT

class RouteProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    execution_route: ExecutionRoute
    entities: dict = Field(default_factory=dict)
    resolved_query: str = ""
    clarification: str | None = None
    # 复合跨领域诉求的子任务拆解（仅 execution_route == "multi_intent_dispatch" 时由模型填写）
    sub_tasks: list[SubTask] = Field(default_factory=list, max_length=3)
    # Existing business flows consume these data slots after routing; they do not
    # choose or override the top-level route.
    order_id: str | None = None
    ticket_no: str | None = None
    refund_id: str | None = None
    refund_product_mentions: list[str] | None = Field(default=None, max_length=5)
    refund_issue_quote: str | None = Field(default=None, max_length=1000)
    product_ids: list[str] | None = None
    cart_quantity: int | None = Field(default=None, ge=1, le=99)

    @field_validator("entities")
    @classmethod
    def known_entity_fields_only(cls, value: dict) -> dict:
        allowed = {"order_id", "ticket_no", "refund_id", "product_reference", "sku", "topic"}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError("unsupported entity fields")
        return value


async def classify(query: str, history: str = "", workflow_state: str = "") -> RouteProposal:
    model_name = llm.resolve_slot("intent")[0]
    model = llm.structured(RouteProposal, model=model_name, slot="intent")
    return await (ROUTE_CLASSIFIER_PROMPT | model).ainvoke({
        "query": query,
        "history": history or "(无)",
        "workflow_state": workflow_state or "(无活动流程)",
    })
