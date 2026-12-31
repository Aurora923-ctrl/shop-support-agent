from app.graph.build import _builder


def test_graph_has_all_nodes():
    g = _builder().compile()
    view = g.get_graph()
    names = set(view.nodes)
    for n in ["route_request", "retrieve_knowledge", "confidence_check",
              "main_agent", "agent_tools", "prepare_ticket", "ticket_clarify_reply",
              "confirm_ticket", "execute_ticket", "ticket_reply", "ticket_cancelled_reply",
              "ticket_failure_reply", "handoff_reply", "complaint_reply", "script_reply",
              "fallback_reply", "select_refund_order", "select_refund_item",
              "select_refund_status_order", "refund_status_reply",
              "collect_refund_description", "refund_reply", "log"]:
        assert n in names, f"缺节点 {n}"
    assert "resolve_reference" not in names
    assert "fetch_order" not in names
    assert "retrieve_policy" not in names
    assert "refund_policy_explanation" not in names
    assert ("collect_refund_description", "refund_reply") in {
        (edge.source, edge.target) for edge in view.edges
    }
    assert "chitchat_reply" not in names, "chitchat_reply 应已被 script_reply 取代"


def test_graph_compiles_with_checkpointer():
    from langgraph.checkpoint.memory import InMemorySaver
    g = _builder().compile(checkpointer=InMemorySaver())
    assert g is not None
