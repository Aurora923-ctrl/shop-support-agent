from app.db.models import Conversation, Ticket
from app.tools.builtin.tickets import create_ticket, query_ticket_status


def test_conversation_id_hidden_from_model_schema():
    # InjectedToolArg 的参数不应出现在暴露给 LLM 的 args schema 里。
    #
    # 注意:get_input_schema() 返回的是「完整」输入 schema(含 InjectedToolArg 参数,
    # 因为 ainvoke 时仍需要这个值),不会做注入参数过滤——实测(langchain-core 1.4.9)
    # 其 properties 里 description/ticket_type/conversation_id 三者都在。
    # 真正「模型可见」的 schema 是 tool_call_schema(BaseTool.args 属性、以及
    # bind_tools 时 convert_to_openai_tool 用的都是它),它才会按 InjectedToolArg
    # 过滤掉注入参数——实测其 properties 只剩 description/ticket_type,
    # 与 convert_to_openai_tool(create_ticket) 生成的 OpenAI function schema 一致。
    # 故本测试断言用 tool_call_schema,才是对「模型看不到 conversation_id」的正确验证。
    schema = create_ticket.tool_call_schema.model_json_schema()
    props = schema.get("properties", {})
    assert "description" in props and "ticket_type" in props
    assert "conversation_id" not in props        # 关键:模型看不到会话主键
    assert "idempotency_key" not in props        # 幂等键同样只能由服务端注入
    assert "ticket_material_snapshot" not in props
    assert "user_id" not in props
    assert "control_version" not in props


async def test_create_ticket_injects_conversation_id_and_writes(db_session_factory, db_clean):
    async with db_session_factory() as s:
        conv = Conversation(user_id="u1")
        s.add(conv)
        await s.commit()
        cid = conv.id
    r = await create_ticket.ainvoke(
        {"description": "商品损坏要退货", "ticket_type": "售后", "conversation_id": cid,
         "idempotency_key": "test-ticket-turn-1",
         "ticket_material_snapshot": {
             "ticket_type": "售后", "description": "商品损坏要退货",
             "origin_message_id": 1, "issue_index": 0},
         "user_id": "u1", "control_version": 0}
    )
    assert r["ticket_no"].startswith("T")
    assert r["status"] == "已创建工单"
    async with db_session_factory() as s:
        t = await s.get(Ticket, r["ticket_no"])
        assert (t is not None and t.conversation_id == cid
                and t.idempotency_key == "test-ticket-turn-1")


async def test_query_ticket_status_only_returns_current_users_ticket(
    db_session_factory, db_clean
):
    async with db_session_factory() as s:
        mine = Conversation(user_id="u1")
        other = Conversation(user_id="someone-else")
        s.add_all([mine, other])
        await s.commit()
        mine_id, other_id = mine.id, other.id

    mine_result = await create_ticket.ainvoke({
        "description": "查询我的售后进度",
        "ticket_type": "售后",
        "conversation_id": mine_id,
        "idempotency_key": "query-status-mine",
        "ticket_material_snapshot": {
            "ticket_type": "售后", "description": "查询我的售后进度"},
        "user_id": "u1", "control_version": 0,
    })
    other_result = await create_ticket.ainvoke({
        "description": "另一用户工单",
        "ticket_type": "售后",
        "conversation_id": other_id,
        "idempotency_key": "query-status-other",
        "ticket_material_snapshot": {
            "ticket_type": "售后", "description": "另一用户工单"},
        "user_id": "someone-else", "control_version": 0,
    })

    found = await query_ticket_status.ainvoke({
        "ticket_no": mine_result["ticket_no"],
        "user_id": "u1",
    })
    hidden = await query_ticket_status.ainvoke({
        "ticket_no": mine_result["ticket_no"],
        "user_id": "someone-else",
    })
    missing = await query_ticket_status.ainvoke({
        "ticket_no": other_result["ticket_no"] + "-missing",
        "user_id": "u1",
    })

    assert found["code"] == "ticket_found"
    assert found["status"] == "待处理"
    assert hidden == missing == {
        "code": "ticket_not_found",
        "error": "未找到可查询的工单",
    }


async def test_query_ticket_status_rejects_empty_identity(db_session_factory, db_clean):
    result = await query_ticket_status.ainvoke({
        "ticket_no": "T202611160000001",
        "user_id": "",
    })
    assert result == {
        "code": "ticket_not_found",
        "error": "未找到可查询的工单",
    }
