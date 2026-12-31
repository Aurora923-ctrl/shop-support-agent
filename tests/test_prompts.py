from app.core.prompts import AGENT_SYSTEM, RAG_ANSWER_PROMPT


def test_agent_system_covers_tool_principles():
    for kw in ["小喵", "工具", "query_faq", "create_ticket", "不要臆造"]:
        assert kw in AGENT_SYSTEM


def test_rag_answer_prompt_renders_query_and_evidence():
    msgs = RAG_ANSWER_PROMPT.format_messages(query="满多少包邮", evidence="[1] 满99元包邮")
    assert msgs[0].type == "system"
    assert "满多少包邮" in msgs[-1].content and "[1]" in msgs[-1].content
