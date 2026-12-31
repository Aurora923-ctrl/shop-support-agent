import pytest
from langchain_core.messages import HumanMessage

from app.graph import nodes


@pytest.mark.asyncio
async def test_route_request_records_task_source_and_model_call_count(monkeypatch):
    async def classify(_query, _history="", _workflow_state=""):
        return nodes.route_classifier.RouteProposal(execution_route="product_knowledge")

    monkeypatch.setattr(nodes.route_classifier, "classify", classify)
    result = await nodes.route_request({
        "messages": [HumanMessage("商品有什么颜色")],
    })

    assert result["route_source_layer"] == "context_router"
    assert result["trace"]["route_model_call_count"] == 1
