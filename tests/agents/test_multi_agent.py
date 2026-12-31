"""Unit & end-to-end graph tests for online transactional Multi-Agent (Step 2)."""
import asyncio
from types import SimpleNamespace
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agents import specialists, synthesizer
from app.agents.schemas import ActionProposal, SpecialistReport, SubTask
from app.agents.verifier import verify_specialist_report
from app.config import settings
from app.graph import nodes, route_policy
from app.graph.build import build_graph
from app.services.knowledge_read_service import KnowledgeReadResult
from app.services.order_read_service import OrderReadResult


def test_route_policy_downgrades_single_domain_multi_intent():
    """收益门控：只有 1 个业务域或同域重复时，确定性降级回单意图快路径。"""
    res = route_policy.resolve(
        execution_route="multi_intent_dispatch",
        source_layer="context_router",
        reason_code="context_route:multi_intent_dispatch",
        model_call_count=1,
        route_context={
            "sub_tasks": [
                {"domain": "knowledge", "sub_query": "七天无理由退货规则"},
                {"domain": "knowledge", "sub_query": "拆封能不能退"},
            ],
        },
    )
    assert res.execution_route == "policy_search"
    assert res.reason_code == "multi_agent_below_benefit_threshold"
    assert res.multi_agent_tasks == []


def test_route_policy_downgrades_when_disabled(monkeypatch):
    monkeypatch.setattr(settings, "multi_agent_enabled", False)
    res = route_policy.resolve(
        execution_route="multi_intent_dispatch",
        source_layer="context_router",
        reason_code="context_route:multi_intent_dispatch",
        model_call_count=1,
        route_context={
            "order_id": "ORD1001",
            "sub_tasks": [
                {"domain": "order_logistics", "sub_query": "查订单 1001 物流"},
                {"domain": "knowledge", "sub_query": "拆封能退货吗"},
            ],
        },
    )
    assert res.reason_code == "multi_agent_disabled"
    assert res.multi_agent_tasks == []


def test_route_policy_admits_distinct_domains_and_inherits_entities(monkeypatch):
    monkeypatch.setattr(settings, "multi_agent_enabled", True)
    res = route_policy.resolve(
        execution_route="multi_intent_dispatch",
        source_layer="context_router",
        reason_code="context_route:multi_intent_dispatch",
        model_call_count=1,
        route_context={
            "order_id": "ORD1001",
            "sub_tasks": [
                {"domain": "order_logistics", "sub_query": "查物流"},
                {"domain": "knowledge", "sub_query": "拆封能退货吗"},
            ],
        },
    )
    assert res.execution_route == "multi_intent_dispatch"
    assert len(res.multi_agent_tasks) == 2
    assert res.multi_agent_tasks[0]["task_id"] == "t1"
    assert res.multi_agent_tasks[0]["entities"]["order_id"] == "ORD1001"
    assert res.multi_agent_tasks[1]["task_id"] == "t2"


def test_verifier_passes_grounded_handles_and_rejects_forged_handles():
    good = SpecialistReport(
        task_id="t1",
        domain="order_logistics",
        status="ok",
        summary_facts=["订单 ORD1001 已发货"],
        verifiable_handles=["ORD1001"],
        raw_handles_ledger=["ORD1001", "SF9988"],
    )
    checked_good, v_good = verify_specialist_report(good)
    assert v_good.passed is True
    assert checked_good.status == "ok"

    forged = SpecialistReport(
        task_id="t2",
        domain="presales",
        status="ok",
        summary_facts=["推荐商品 SKU-FAKE"],
        verifiable_handles=["SKU-FAKE"],
        raw_handles_ledger=["SKU-01"],
        action_proposals=[
            ActionProposal(type="add_to_cart", label="加购", payload={"product_id": "SKU-FAKE"}),
            ActionProposal(type="add_to_cart", label="加购真实款", payload={"product_id": "SKU-01"}),
        ],
    )
    checked_bad, v_bad = verify_specialist_report(forged)
    assert v_bad.passed is False
    assert v_bad.unverified_handles == ["SKU-FAKE"]
    assert v_bad.stripped_proposals == 1
    assert checked_bad.status == "insufficient_evidence"
    assert checked_bad.stop_reason == "unverified_handle"
    assert [p.payload["product_id"] for p in checked_bad.action_proposals] == ["SKU-01"]


@pytest.mark.asyncio
async def test_specialist_timeout_degrades_gracefully(monkeypatch):
    async def slow_knowledge(*args, **kwargs):
        await asyncio.sleep(0.5)
        return KnowledgeReadResult(
            status="strong", seed_query="q", evidence_strong=True, evidence_confidence=0.9,
        )

    monkeypatch.setattr(specialists.knowledge_read_service, "search_verified_knowledge", slow_knowledge)
    task = SubTask(task_id="t1", domain="knowledge", sub_query="保修政策")
    rep = await specialists.execute_specialist(task, timeout_seconds=0.05)
    assert rep.status == "timeout"
    assert rep.stop_reason.startswith("timeout_")
    assert any(p.type == "transfer_human" for p in rep.action_proposals)


@pytest.mark.asyncio
async def test_end_to_end_graph_multi_intent_parallel_fanout_fanin(monkeypatch):
    """端到端跑通主图：route_request → dispatch → 并行 Send×2 → synthesize → log。"""
    monkeypatch.setattr(settings, "multi_agent_enabled", True)

    async def fake_classify(query, history="", workflow_state=""):
        return SimpleNamespace(
            execution_route="multi_intent_dispatch",
            resolved_query=query,
            clarification=None,
            entities={"order_id": "ORD1001"},
            order_id="ORD1001",
            ticket_no=None,
            refund_id=None,
            refund_product_mentions=None,
            refund_issue_quote=None,
            product_ids=None,
            cart_quantity=None,
            sub_tasks=[
                SubTask(task_id="t1", domain="order_logistics", sub_query="查订单 1001 物流", entities={"order_id": "ORD1001"}),
                SubTask(task_id="t2", domain="knowledge", sub_query="拆封还能七天无理由退货吗"),
            ],
        )

    async def fake_order_read(user_id, order_id, conversation_id=0, **kwargs):
        return OrderReadResult(
            status="ok",
            order={"order_id": "ORD1001", "product": "降噪耳机", "status": "已发货", "amount": 499, "tracking_no": "SF123"},
            logistics={"tracking_no": "SF123", "status": "运输中", "current_city": "上海", "trace": ["已到达上海"]},
            handles=["ORD1001", "SF123"],
        )

    async def fake_knowledge_read(query, **kwargs):
        return KnowledgeReadResult(
            status="strong",
            seed_query=query,
            evidence_strong=True,
            evidence_confidence=0.92,
            citations=[{
                "n": 1,
                "id": "chunk-99",
                "section_path": "售后/退换货",
                "question": "拆封能否七天无理由退货",
                "answer": "未影响二次销售支持七天无理由退货",
                "content_type": "faq",
            }],
            evidence_text="[1] 售后/退换货 | 未影响二次销售支持七天无理由退货",
            handles=["chunk-99"],
        )

    class FakeModel:
        async def ainvoke(self, msgs):
            return AIMessage(content="1. 您的订单 ORD1001 已到达上海；2. 未影响二次销售支持七天无理由退货[1]。")

    async def fake_log_node(state):
        return {}

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    monkeypatch.setattr(specialists.order_read_service, "fetch_order_and_logistics", fake_order_read)
    monkeypatch.setattr(specialists.knowledge_read_service, "search_verified_knowledge", fake_knowledge_read)
    monkeypatch.setattr(synthesizer, "get_chat_model", lambda: FakeModel())
    monkeypatch.setattr(nodes, "log_node", fake_log_node)

    graph = build_graph()
    out = await graph.ainvoke({
        "messages": [HumanMessage(content="帮我查下订单 1001 物流，另外拆封还能七天无理由退吗")],
        "user_id": "u1",
        "conversation_id": 100,
        "specialist_reports": None,
        "trace": None,
    })

    assert out["execution_route"] == "multi_intent_dispatch"
    assert len(out["specialist_reports"]) == 2
    assert {r["domain"] for r in out["specialist_reports"]} == {"order_logistics", "knowledge"}
    assert len(out["citations"]) == 1
    assert out["citations"][0]["id"] == "chunk-99"
    assert "ORD1001" in out["messages"][-1].content
    assert "[1]" in out["messages"][-1].content


@pytest.mark.asyncio
async def test_stream_events_emits_subagent_status_and_partial_timeout_degradation(monkeypatch):
    """Step 3 验收：并发两专家一个成功一个超时 → 实时推送 subagent_status、不崩流、降级出答复+转人工。"""
    from app.graph import runtime

    monkeypatch.setattr(settings, "multi_agent_enabled", True)
    monkeypatch.setattr(settings, "multi_agent_specialist_timeout_seconds", 0.05)

    async def fake_classify(query, history="", workflow_state=""):
        return SimpleNamespace(
            execution_route="multi_intent_dispatch",
            resolved_query=query,
            clarification=None,
            entities={"order_id": "ORD1001"},
            order_id="ORD1001",
            ticket_no=None,
            refund_id=None,
            refund_product_mentions=None,
            refund_issue_quote=None,
            product_ids=None,
            cart_quantity=None,
            sub_tasks=[
                SubTask(task_id="t1", domain="order_logistics", sub_query="查订单 1001 物流", entities={"order_id": "ORD1001"}),
                SubTask(task_id="t2", domain="knowledge", sub_query="保修政策"),
            ],
        )

    async def fake_order_read(user_id, order_id, conversation_id=0, **kwargs):
        return OrderReadResult(
            status="ok",
            order={"order_id": "ORD1001", "product": "降噪耳机", "status": "已发货", "amount": 499, "tracking_no": "SF123"},
            logistics={"tracking_no": "SF123", "status": "运输中", "current_city": "上海", "trace": ["已到达上海"]},
            handles=["ORD1001", "SF123"],
        )

    async def slow_knowledge_read(query, **kwargs):
        await asyncio.sleep(0.3)
        return KnowledgeReadResult(
            status="strong", seed_query=query, evidence_strong=True, evidence_confidence=0.9,
        )

    class FailingModel:
        async def ainvoke(self, msgs):
            raise RuntimeError("llm down")

    async def fake_log_node(state):
        return {}

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    monkeypatch.setattr(specialists.order_read_service, "fetch_order_and_logistics", fake_order_read)
    monkeypatch.setattr(specialists.knowledge_read_service, "search_verified_knowledge", slow_knowledge_read)
    monkeypatch.setattr(synthesizer, "get_chat_model", lambda: FailingModel())
    monkeypatch.setattr(nodes, "log_node", fake_log_node)

    graph = build_graph()
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)

    events = []
    async for ev in runtime._stream_events(
        101,
        {
            "messages": [HumanMessage(content="查订单 1001 物流并问保修政策")],
            "user_id": "u1",
            "conversation_id": 101,
            "specialist_reports": None,
            "trace": None,
        },
    ):
        events.append(ev)

    status_events = [e for e in events if e["type"] == "subagent_status"]
    assert any(e["domain"] == "order_logistics" and e["status"] == "started" for e in status_events)
    assert any(e["domain"] == "order_logistics" and e["status"] == "ok" for e in status_events)
    assert any(e["domain"] == "knowledge" and e["status"] == "timeout" for e in status_events)

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    full_text = "".join(deltas)
    assert "ORD1001" in full_text
    assert "超时" in full_text

    action_events = [e for e in events if e["type"] == "actions"]
    assert action_events
    assert any(a["type"] == "transfer_human" for a in action_events[0]["items"])


@pytest.mark.asyncio
async def test_chat_api_streams_subagent_status_sse(monkeypatch):
    """验证 /api/chat SSE 接口将 subagent_status 事件透传给前端。"""
    import httpx
    from app.api import chat as chat_api
    from app.auth.dependencies import Principal, get_current_principal
    from app.main import app

    async def fake_preflight(user_id, cid):
        return {"control_mode": "bot", "pending_status": "none", "control_version": 1}

    async def fake_stream_turn(user_id, message, cid, client_message_id=None):
        yield {"type": "subagent_status", "task_id": "t1", "domain": "order_logistics",
               "label": "订单与物流核查", "status": "started"}
        yield {"type": "subagent_status", "task_id": "t1", "domain": "order_logistics",
               "label": "订单与物流核查", "status": "ok", "elapsed_ms": 120}
        yield {"type": "delta", "text": "已为您同步核查完成。"}
        yield {"type": "done", "conversation_id": 101}

    monkeypatch.setattr(chat_api.runtime, "preflight_turn", fake_preflight)
    monkeypatch.setattr(chat_api.runtime, "stream_turn", fake_stream_turn)
    app.dependency_overrides[get_current_principal] = lambda: Principal(
        user_id="u1", username="u1", role="customer", session_id_hash="test",
    )
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/api/chat", json={"message": "查物流并问退货政策", "conversation_id": 101})
        assert resp.status_code == 200
        body = resp.text
        assert '"event": "subagent_status"' in body
        assert '"domain": "order_logistics"' in body
        assert '"elapsed_ms": 120' in body
        assert '"delta": "已为您同步核查完成。"' in body
    finally:
        app.dependency_overrides.pop(get_current_principal, None)


def test_route_policy_blocks_multi_agent_during_active_flow(monkeypatch):
    """断点 3 验证：存在活跃等待流程时，服务端确定性拦截 multi_intent_dispatch。"""
    monkeypatch.setattr(settings, "multi_agent_enabled", True)
    res = route_policy.resolve(
        execution_route="multi_intent_dispatch",
        source_layer="context_router",
        reason_code="context_route:multi_intent_dispatch",
        model_call_count=1,
        state={"active_flow": "ticket"},
        route_context={
            "sub_tasks": [
                {"domain": "order_logistics", "sub_query": "查物流"},
                {"domain": "knowledge", "sub_query": "问政策"},
            ],
        },
    )
    assert res.execution_route == "create_ticket"
    assert res.reason_code == "multi_agent_blocked_by_active_flow:ticket"
    assert res.multi_agent_tasks == []


def test_fan_out_empty_tasks_falls_back_to_synthesize():
    """断点 4 验证：空任务列表不跳过 synthesize_reports 与 log。"""
    from app.agents import dispatch as ma_dispatch

    assert ma_dispatch.fan_out_sends({"multi_agent_tasks": []}) == "synthesize_reports"


@pytest.mark.asyncio
async def test_multi_agent_presales_and_diagnosis_align_frontend_actions_and_backfill_candidates(monkeypatch):
    """断点 1 & 2 验证：对齐前端 quality_refund_form/draft 与 add_to_cart 协议，并回填 presales_candidates。"""
    from app.services.diagnosis_read_service import DiagnosisReadResult
    from app.services.presales_read_service import PresalesReadResult

    monkeypatch.setattr(settings, "multi_agent_enabled", True)

    async def fake_classify(query, history="", workflow_state=""):
        return SimpleNamespace(
            execution_route="multi_intent_dispatch",
            resolved_query=query,
            clarification=None,
            entities={"order_id": "ORD1001"},
            order_id="ORD1001",
            ticket_no=None,
            refund_id=None,
            refund_product_mentions=None,
            refund_issue_quote=None,
            product_ids=None,
            cart_quantity=None,
            sub_tasks=[
                SubTask(task_id="t1", domain="aftersales_diagnosis", sub_query="耳机左耳无声能退吗", entities={"order_id": "ORD1001"}),
                SubTask(task_id="t2", domain="presales", sub_query="500元内降噪耳机推荐"),
            ],
        )

    async def fake_diag(user_id, query, **kwargs):
        return DiagnosisReadResult(
            status="ok",
            order_id="ORD1001",
            product_id="SKU-OLD",
            product_name="旧耳机",
            facts_summary="订单 ORD1001 在保修期内，支持申请商品退款。",
            proposed_action="quality_refund_form",
            refund_owned=True,
            refund_draft={
                "order_id": "ORD1001",
                "order_item_id": 11,
                "product_name": "旧耳机",
                "description": "左耳无声申请退款",
            },
            handles=["ORD1001", "SKU-OLD"],
        )

    async def fake_presales(query, **kwargs):
        return PresalesReadResult(
            status="ok",
            candidates=[
                {"product_id": "SKU-NEW1", "product_name": "静谧Pro耳机", "price": 499, "warranty_months": 12, "stock": 18, "spec": "标准版"},
            ],
            handles=["SKU-NEW1"],
        )

    class FakeModel:
        async def ainvoke(self, msgs):
            return AIMessage(content="1. 订单 ORD1001 支持申请商品退款；2. 推荐静谧Pro耳机（¥499）。")

    async def fake_log_node(state):
        return {}

    monkeypatch.setattr(nodes.route_classifier, "classify", fake_classify)
    monkeypatch.setattr(specialists.diagnosis_read_service, "run_readonly_diagnosis", fake_diag)
    monkeypatch.setattr(specialists.presales_read_service, "search_presales_readonly", fake_presales)
    monkeypatch.setattr(synthesizer, "get_chat_model", lambda: FakeModel())
    monkeypatch.setattr(nodes, "log_node", fake_log_node)

    graph = build_graph()
    out = await graph.ainvoke({
        "messages": [HumanMessage(content="订单1001耳机左耳无声能退吗，顺便推一款500内耳机")],
        "user_id": "u1",
        "conversation_id": 200,
        "specialist_reports": None,
        "trace": None,
    })

    actions = out["suggested_actions"]
    refund_action = next((a for a in actions if a["type"] == "quality_refund_form"), None)
    assert refund_action is not None
    assert refund_action["draft"]["order_id"] == "ORD1001"
    assert refund_action["draft"]["order_item_id"] == 11
    assert any(a["type"] == "add_to_cart" for a in actions)

    # 关键验证：回填了已验真的 presales_candidates，确保用户点「加入购物车」下一轮不断链
    assert len(out["presales_candidates"]) == 1
    assert out["presales_candidates"][0]["product_id"] == "SKU-NEW1"


@pytest.mark.asyncio
async def test_synthesizer_rejects_hallucinated_handles_and_citations(monkeypatch):
    """P1 验真闭环：Synthesizer LLM 编造未在专家账本出现的商品号或越界角标时，自动拦截并降级确定性拼接。"""
    class HallucinatingModel:
        async def ainvoke(self, msgs):
            return AIMessage(content="推荐您购买 SKU-FAKE999，并参考售后规则[9]。")

    monkeypatch.setattr(synthesizer, "get_chat_model", lambda: HallucinatingModel())
    rep = SpecialistReport(
        task_id="t1",
        domain="presales",
        status="ok",
        summary_facts=["商品 P1001「智能猫砂盆」(标准装)：价格 ¥899，保修 12 个月，库存 10"],
        verifiable_handles=["P1001"],
        raw_handles_ledger=["P1001"],
    )
    out = await synthesizer.synthesize_node({
        "messages": [HumanMessage(content="推荐一款猫砂盆")],
        "specialist_reports": [rep.model_dump()],
    })
    assert "SKU-FAKE999" not in out["messages"][-1].content
    assert "P1001" in out["messages"][-1].content
    trace = out["trace"]["multi_agent_synthesis"]
    assert trace["synthesis_verified"] is False
    assert "SKU-FAKE999" in trace["synthesis_verify_reason"]
    assert "[9]" in trace["synthesis_verify_reason"]



