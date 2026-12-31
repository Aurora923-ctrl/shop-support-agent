"""意向单只读接口(路由层,仓储打桩;真库 upsert/合并行为在
tests/presales/test_cart_repository.py 覆盖)。"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture()
def cart_client():
    from app.api.cart import router
    from app.auth.dependencies import Principal, get_current_principal
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.dependency_overrides[get_current_principal] = lambda: Principal(
        user_id="u1", username="test-u1", role="customer", session_id_hash="test"
    )
    return TestClient(test_app)


def test_active_cart_returns_snapshot_for_current_user(cart_client, monkeypatch):
    from app.api import cart as api
    seen = {}

    async def fake_active(user_id):
        seen["user_id"] = user_id
        return {"cart_no": "C20261118001", "status": "draft", "total_amount": 899.0,
                "items": [{"product_id": "P1001", "product_name": "猫砂盆",
                           "unit_price": 899.0, "quantity": 1}]}

    monkeypatch.setattr(api.cart_repository, "get_active_cart", fake_active)
    r = cart_client.get("/api/cart/active")
    assert r.status_code == 200
    assert seen["user_id"] == "u1"   # 归属只认登录态,不接受外部用户字段
    cart = r.json()["cart"]
    assert cart["cart_no"] == "C20261118001"
    assert cart["items"][0]["product_id"] == "P1001"
    assert cart["total_amount"] == 899.0


def test_active_cart_null_when_no_draft(cart_client, monkeypatch):
    from app.api import cart as api

    async def fake_active(user_id):
        return None

    monkeypatch.setattr(api.cart_repository, "get_active_cart", fake_active)
    r = cart_client.get("/api/cart/active")
    assert r.status_code == 200
    assert r.json() == {"cart": None}


@pytest.mark.asyncio
async def test_cart_route_served_by_main_app(monkeypatch):
    """经真实 app 请求验证路由已注册(本 FastAPI 版本 include_router 为惰性展开,
    不能靠遍历 app.routes 断言);鉴权由 conftest 的 _legacy_api_auth 统一打桩。"""
    import httpx

    from app.api import cart as api
    from app.main import app

    async def fake_active(user_id):
        return None

    monkeypatch.setattr(api.cart_repository, "get_active_cart", fake_active)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        r = await client.get("/api/cart/active")
    assert r.status_code == 200
    assert r.json() == {"cart": None}
