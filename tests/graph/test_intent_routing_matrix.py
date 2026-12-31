from app.graph.build import _builder
from app.graph.route_policy import resolve
from app.graph.routing import route_by_request


CASES = [
    ("logistics_status_lookup", "direct_query"),
    ("order_status_lookup", "direct_query"),
    ("ticket_status_lookup", "main_agent"),
    ("product_knowledge", "retrieve_knowledge"),
    ("refund_status_lookup", "select_refund_status_order"),
    ("refund_application_prepare", "select_refund_order"),
    ("policy_search", "retrieve_knowledge"),
    ("after_sales_status_lookup", "main_agent"),
    ("repair_or_warranty", "after_sales_entry"),
    ("complaint", "complaint_reply"),
    ("create_ticket", "prepare_ticket"),
    ("transfer_human", "handoff_reply"),
    ("chitchat", "script_reply"),
    ("clarify", "script_reply"),
    ("business_fallback", "main_agent"),
    ("add_to_cart", "prepare_cart_selection"),
    ("product_recommendation", "prepare_presales_query"),
]


def test_each_execution_route_connects_to_its_graph_entry():
    graph = _builder().compile()
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    for execution_route, expected_entry in CASES:
        assert route_by_request({"execution_route": execution_route}) == execution_route
        assert ("route_request", expected_entry) in edges, execution_route


def test_route_vocabulary_has_no_duplicate_values():
    assert len({route for route, _ in CASES}) == len(CASES)
