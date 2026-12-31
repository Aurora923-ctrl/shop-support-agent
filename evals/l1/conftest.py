"""L1 公共夹具：把整图运行所需的外部依赖全部替换成确定性替身。

- 模型：任务路由与聊天模型由用例注入脚本化替身；
- 工具清单：只保留内置工具，不拉 MCP；
- 持久化副作用：create_ticket / append_message / 审计一律 mock，不连真实业务库。

整图用 InMemorySaver 编译，因此 L1 用例零 token、零真实数据库、可重复，
直接 `pytest evals/l1` 运行，不进默认 testpaths（普通单测）。
"""
import pytest

from app.graph import nodes


_TASK_REPORTS = {
    "test_refund_order_selection_resume_rechecks_ownership":
        ("refund-order-selection-resume", "interrupt_sequence, final_state, answer"),
    "test_ticket_cancel_is_a_hard_no_write":
        ("ticket-cancel-before-write", "confirmation, side_effects, answer"),
    "test_ticket_confirmation_is_required_before_single_write":
        ("ticket-confirm-before-write", "confirmation, write_count, answer"),
    "test_repeated_ticket_resume_is_idempotent":
        ("ticket-idempotency-same-turn", "idempotency_key, duplicate_side_effect, answer"),
    "test_ticket_write_timeout_is_reported_as_uncertain":
        ("ticket-write-timeout-uncertain", "failure_semantics, side_effects, recovery"),
    "test_ticket_invalid_resume_value_cannot_authorize_write":
        ("ticket-invalid-resume-value", "resume_validation, side_effects, answer"),
    "test_multiple_ticket_tool_calls_create_at_most_one_ticket":
        ("ticket-multiple-write-calls", "duplicate_side_effect, business_state"),
    "test_refund_selection_interrupts_without_submission":
        ("refund-select-order-interrupt", "interrupt_sequence, side_effects"),
    "test_complaint_offers_human_options_without_creating_ticket":
        ("complaint-escalation-no-write", "available_actions, side_effects"),
    "test_chitchat_uses_no_tools":
        ("chitchat-no-tools", "route, tool_invocations"),
    "test_missing_logistics_argument_is_rejected_before_tool_invocation":
        ("logistics-missing-tracking-arg", "argument_validation, tool_invocations"),
    "test_create_ticket_confirm_flow":
        ("ticket-confirm-before-write", "confirmation, write_count, answer"),
    "test_chitchat_uses_scripted_reply":
        ("chitchat-no-tools", "route, answer"),
}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call" or not report.failed:
        return

    task_id = None
    checks = None
    callspec = getattr(item, "callspec", None)
    if callspec and "task_id" in callspec.params:
        task_id = callspec.params["task_id"]
    else:
        task_id, checks = _TASK_REPORTS.get(item.originalname, (None, None))

    if task_id:
        checks = checks or "tool, answer, state, and side-effect assertions"
        context = f"Agent eval failure: task_id={task_id}; checks={checks}"
        report.sections.append(("Agent evaluation case", context))
        report.longrepr = f"{report.longrepr}\n\n{context}"


@pytest.fixture()
def wire(monkeypatch):
    """返回 wire(model=None)：安装新任务路由替身和工具 mock。

    返回 created 列表，记录 create_ticket 的实际调用，供用例断言写操作是否发生。
    """
    def _wire(task=None, model=None):
        async def fake_task(query, history="", workflow_state=""):
            text = query or ""
            if task:
                selected_task = task
            elif "投诉" in text:
                selected_task = "complaint"
            elif any(k in text for k in ("转人工", "找人工", "人工客服")):
                selected_task = "transfer_human"
            elif any(k in text for k in ("工单", "报修", "维修", "损坏", "漏电")):
                selected_task = "create_ticket"
            elif any(k in text for k in ("退款进度", "退款状态")):
                selected_task = "refund_status_lookup"
            elif any(k in text for k in ("退款", "退货")):
                selected_task = "refund_application_prepare"
            elif any(k in text for k in ("物流", "快递", "发货", "到哪")):
                selected_task = "logistics_status_lookup"
            elif "订单" in text:
                selected_task = "order_status_lookup"
            elif any(k in text for k in ("你好", "您好", "谢谢", "在吗")):
                selected_task = "chitchat"
            else:
                selected_task = "product_knowledge"
            return nodes.route_classifier.RouteProposal(execution_route=selected_task)

        monkeypatch.setattr(nodes.route_classifier, "classify", fake_task)
        if model is not None:
            monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: model)

        from app.tools import registry

        async def only_builtin():
            return registry.builtin_specs()

        monkeypatch.setattr(nodes.registry, "get_all_specs", only_builtin)

        created: list = []

        async def fake_create_ticket(
                cid, description, ticket_type, idempotency_key=None, **kwargs):
            created.append((cid, description, ticket_type))
            return "T-EVAL-001"

        # 用对象形式而非字符串路径：避免 monkeypatch 对 dotted 路径的解析歧义
        monkeypatch.setattr(
            nodes.repository, "create_ticket", fake_create_ticket)

        async def fake_audit(**kwargs):
            return None

        monkeypatch.setattr(
            nodes.engine.repository, "insert_tool_audit", fake_audit)

        async def no_append(*args, **kwargs):
            return 1

        monkeypatch.setattr(nodes.repository, "append_message", no_append)
        return created

    return _wire
