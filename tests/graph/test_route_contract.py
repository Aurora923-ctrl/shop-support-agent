"""路由契约表守卫：17 条执行路由的唯一事实来源必须与图、路由函数保持一致。"""
from app.core.execution_routes import VALID_EXECUTION_ROUTES
from app.graph.build import build_graph
from app.graph.route_contract import ROUTE_CONTRACTS, route_targets
from app.graph.routing import route_by_request


def _graph_nodes() -> set[str]:
    return set(build_graph().get_graph().nodes)


def test_contracts_cover_exactly_all_execution_routes():
    assert set(ROUTE_CONTRACTS) == set(VALID_EXECUTION_ROUTES)


def test_every_route_has_a_mapping_and_target_node():
    nodes = _graph_nodes()
    targets = route_targets()
    for route in VALID_EXECUTION_ROUTES:
        assert route_by_request({"execution_route": route}) == route
        assert targets[route] in nodes, f"{route} 的入口节点 {targets[route]} 不在图中"


def test_failure_exits_exist_in_graph():
    nodes = _graph_nodes()
    for route, contract in ROUTE_CONTRACTS.items():
        if contract.failure_exit:
            assert contract.failure_exit in nodes, (
                f"{route} 的失败出口 {contract.failure_exit} 不在图中")


def test_write_routes_never_run_without_a_confirmation_mechanism():
    for route, contract in ROUTE_CONTRACTS.items():
        if contract.side_effect == "write":
            assert contract.confirmation != "none", f"{route} 有写副作用却没有声明确认机制"
        else:
            assert contract.confirmation in {"none", "interrupt", "api_token", "explicit_command"}


def test_monetary_write_is_confirmed_by_api_token_not_by_model():
    """退款真正的写入不在会话图内：图只做只读准备，写操作凭一次性授权令牌走独立 API。"""
    contract = ROUTE_CONTRACTS["refund_application_prepare"]
    assert contract.side_effect == "write"
    assert contract.confirmation == "api_token"
    assert contract.entry_node == "select_refund_order"