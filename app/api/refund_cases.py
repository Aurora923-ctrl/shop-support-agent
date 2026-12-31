"""Product-level refund HTTP boundary.

退款链路的三段式边界（钱的动作不进模型可达路径）：

1. 会话内只读准备（app/graph/refund_flow.py）
   select_refund_order → select_refund_item → collect_refund_description → refund_reply，
   只读取归属订单/商品并产出 quality_refund_form 草稿；不创建、不修改任何退款数据。
2. 服务端规则与授权（app/core/refund_application.py）
   prepare/save_evidence/preview 依据真实订单事实重算资格与金额，签发一次性授权令牌
   （authorization + payload_hash + decision_id），与对话 checkpoint 完全独立。
3. 独立写 API（本模块 confirm/reconcile）
   confirm 必须携带上述令牌与严格布尔确认，服务端核对后才调用支付/退款提供方；
   幂等键与案件状态机保证重试不重复退款。

跨边界闭环由 tests/test_refund_closed_loop.py 固定：图内草稿 → HTTP prepare → 凭证 →
HTTP preview → HTTP confirm → 回到图内"退款进度"查询看到最终案件状态。
"""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from sqlalchemy.exc import SQLAlchemyError

from app.auth.dependencies import (
    Principal, get_current_principal, require_admin, require_csrf,
)
from app.core.refund_application import RefundApplicationService
from app.db.refund_repository import RefundError

router = APIRouter(prefix="/api/refund-cases", tags=["refund-cases"])
service = RefundApplicationService()


class PrepareRefund(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: int = Field(gt=0)
    order_id: str = Field(min_length=1, max_length=32)
    order_item_id: int = Field(gt=0, strict=True)
    description: str = Field(min_length=4, max_length=1000)
    reason_code: Literal["quality_issue", "unshipped_refund"] = "quality_issue"


class ConfirmRefund(BaseModel):
    model_config = ConfigDict(extra="forbid")
    authorization: str = Field(min_length=32, max_length=128)
    payload_hash: str = Field(min_length=64, max_length=64)
    decision_id: str = Field(min_length=1, max_length=64)
    confirmed: StrictBool


class ReviewRefund(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approve: StrictBool
    reason: str = Field(min_length=4, max_length=1000)


async def invoke(awaitable):
    try:
        return await awaitable
    except RefundError as exc:
        raise HTTPException(exc.status, detail={"code": exc.code}) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(503, detail={
            "code": "refund_result_unknown",
            "message": "暂时无法确认处理结果，请查询案件状态，勿重复提交。",
        }) from exc


@router.post("")
async def prepare(req: PrepareRefund, principal: Principal = Depends(get_current_principal)):
    return await invoke(service.prepare(
        principal.user_id, req.conversation_id, req.order_id,
        req.order_item_id, req.description, reason_code=req.reason_code))


@router.get("")
async def list_cases(principal: Principal = Depends(get_current_principal)):
    return await invoke(service.list_cases(principal.user_id))


@router.get("/{case_id}")
async def detail(case_id: str, principal: Principal = Depends(get_current_principal)):
    return await invoke(service.detail(principal.user_id, case_id))


@router.post("/{case_id}/preview")
async def preview(case_id: str, principal: Principal = Depends(get_current_principal)):
    return await invoke(service.preview(principal.user_id, case_id))


@router.post("/{case_id}/confirm")
async def confirm(case_id: str, req: ConfirmRefund,
                  principal: Principal = Depends(get_current_principal)):
    return await invoke(service.confirm(
        principal.user_id, case_id, req.authorization, req.payload_hash,
        req.decision_id, req.confirmed))


@router.post("/{case_id}/reconcile")
async def reconcile(case_id: str, principal: Principal = Depends(get_current_principal)):
    return await invoke(service.reconcile(principal.user_id, case_id))


@router.post("/{case_id}/review")
async def review(case_id: str, req: ReviewRefund,
                 principal: Principal = Depends(require_admin),
                 _csrf=Depends(require_csrf)):
    return await invoke(service.review(
        case_id, principal.user_id, principal.role, req.approve, req.reason))
