"""Validate one model/rule route proposal and apply server-owned route gates."""
from pydantic import BaseModel, ConfigDict, Field

from app import config
from app.agents.schemas import DOMAIN_TO_SINGLE_ROUTE, SubTask
from app.core.execution_routes import VALID_EXECUTION_ROUTES


class ValidatedRoute(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    execution_route: str
    reason_code: str
    source_layer: str
    clarification: str = ""
    model_call_count: int = Field(ge=0, le=1)
    direct_query_eligible: bool = False
    direct_query_reason: str = "not_applicable"
    multi_agent_tasks: list[dict] = Field(default_factory=list)


def _normalize_sub_tasks(raw_tasks: list | None, fallback_entities: dict) -> list[dict]:
    """按领域去重、补齐 task_id 与共享实体，并截断至配置并发上限。"""
    if not raw_tasks:
        return []
    deduped: list[dict] = []
    seen_domains: set[str] = set()
    limit = config.settings.multi_agent_max_parallel
    for raw in raw_tasks:
        try:
            task = raw if isinstance(raw, SubTask) else SubTask.model_validate(raw)
        except Exception:  # noqa: BLE001
            continue
        if task.domain in seen_domains:
            continue
        seen_domains.add(task.domain)
        merged_entities = dict(task.entities or {})
        if (task.domain in {"order_logistics", "aftersales_diagnosis"}
                and not merged_entities.get("order_id")
                and fallback_entities.get("order_id")):
            merged_entities["order_id"] = fallback_entities["order_id"]
        if (task.domain == "presales"
                and not merged_entities.get("product_ids")
                and fallback_entities.get("product_ids")):
            merged_entities["product_ids"] = fallback_entities["product_ids"]
        tid = task.task_id.strip() or f"t{len(deduped) + 1}"
        deduped.append({
            "task_id": tid,
            "domain": task.domain,
            "sub_query": task.sub_query.strip(),
            "entities": merged_entities,
        })
        if len(deduped) >= limit:
            break
    return deduped


def resolve(*, execution_route: str, source_layer: str, reason_code: str,
            model_call_count: int, clarification: str = "", state: dict | None = None,
            route_context: dict | None = None) -> ValidatedRoute:
    """Keep the proposed route as the only route label; apply deterministic gates.

    Invalid or unsafe proposals fail closed into clarify/business fallbacks. There is
    deliberately no separate task-to-execution-route mapping.
    """
    state = state or {}
    route_context = route_context or {}
    if execution_route not in VALID_EXECUTION_ROUTES:
        execution_route = "clarify"
        reason_code = "invalid_execution_route"
        clarification = clarification or "抱歉，我没能确定您现在要办理什么，请再具体说一下。"

    # 收益门控（借鉴 DeerFlow）：多 Agent 仅在开关开启、无活跃前台等待流程且具备 ≥2 个不同领域子任务时放行；
    # 存在活跃等待流程、单领域或关闭态时，确定性降级回原生单意图快路径，绝不为多 Agent 而多 Agent。
    _ACTIVE_FLOW_ROUTE = {
        "ticket": "create_ticket",
        "presales": "product_recommendation",
        "diagnosis": "repair_or_warranty",
    }
    validated_tasks: list[dict] = []
    if execution_route == "multi_intent_dispatch":
        active_flow = str(state.get("active_flow") or "")
        candidate_entities = dict(state.get("entities") or {})
        candidate_entities.update(route_context.get("entities") or {})
        if not candidate_entities.get("order_id"):
            candidate_entities["order_id"] = route_context.get("order_id") or state.get("order_id")
        normalized = _normalize_sub_tasks(route_context.get("sub_tasks"), candidate_entities)
        if active_flow in _ACTIVE_FLOW_ROUTE:
            execution_route = _ACTIVE_FLOW_ROUTE[active_flow]
            reason_code = f"multi_agent_blocked_by_active_flow:{active_flow}"
        elif not config.settings.multi_agent_enabled:
            execution_route = (
                DOMAIN_TO_SINGLE_ROUTE.get(normalized[0]["domain"], "business_fallback")
                if normalized else "business_fallback"
            )
            reason_code = "multi_agent_disabled"
        elif len(normalized) < 2:
            execution_route = (
                DOMAIN_TO_SINGLE_ROUTE.get(normalized[0]["domain"], "business_fallback")
                if normalized else "business_fallback"
            )
            reason_code = "multi_agent_below_benefit_threshold"
        else:
            validated_tasks = normalized

    direct_eligible = False
    direct_reason = "not_applicable"
    if execution_route in {"order_status_lookup", "logistics_status_lookup"}:
        from app.graph.direct_query import evaluate_direct_query
        candidate_entities = dict(state.get("entities") or {})
        candidate_entities.update(route_context.get("entities") or {})
        if not candidate_entities.get("order_id"):
            candidate_entities["order_id"] = route_context.get("order_id") or state.get("order_id")
        candidate = {**state, **route_context, "entities": candidate_entities,
                     "execution_route": execution_route}
        direct_eligible, direct_reason = evaluate_direct_query(candidate)
        if not direct_eligible or not config.settings.direct_query_enabled:
            execution_route = "business_fallback"
            reason_code = ("direct_query_disabled" if direct_eligible
                           else f"direct_query_{direct_reason}")

    if execution_route == "add_to_cart" and not config.settings.presales_enabled:
        execution_route = "business_fallback"
        reason_code = "presales_disabled_add_to_cart"
    elif (execution_route == "product_recommendation"
          and source_layer == "state_rule"
          and state.get("presales_flow_status") == "awaiting_preferences"):
        # Active-flow cancellation must still enter the subflow even if the feature
        # switch changed after the clarification was started.
        pass
    elif execution_route == "product_recommendation" and not config.settings.presales_enabled:
        execution_route = "product_knowledge"
        reason_code = "presales_disabled_recommendation"

    return ValidatedRoute(
        execution_route=execution_route, reason_code=reason_code,
        source_layer=source_layer, clarification=clarification,
        model_call_count=model_call_count,
        direct_query_eligible=direct_eligible,
        direct_query_reason=direct_reason,
        multi_agent_tasks=validated_tasks,
    )
