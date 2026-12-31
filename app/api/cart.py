"""售前意向单查询:只读,返回本人活跃购物车草稿。

边界与写路径一致:不创建订单、不扣库存、不接支付;结算交接给用户与现有系统。
归属隔离由仓储按 principal.user_id 查询保证,不接受外部传入的用户字段。
"""
from fastapi import APIRouter, Depends

from app.auth.dependencies import Principal, get_current_principal
from app.db import cart_repository

router = APIRouter()


@router.get("/api/cart/active")
async def get_active_cart(
    principal: Principal = Depends(get_current_principal),
):
    """本人当前活跃意向单(含明细快照);无草稿返回 cart=null。"""
    return {"cart": await cart_repository.get_active_cart(principal.user_id)}
