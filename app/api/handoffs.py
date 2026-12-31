from fastapi import APIRouter, Depends, HTTPException

from app.auth.dependencies import Principal, get_current_principal
from app.core import handoff_application as service
from app.schemas.handoff import HandoffCancelRequest, HandoffCreateRequest

router = APIRouter()


def _raise(exc: service.HandoffError):
    raise HTTPException(status_code=exc.status, detail={"code": exc.code})


@router.post("/api/conversations/{conversation_id}/handoffs")
async def request_handoff(conversation_id: int, req: HandoffCreateRequest,
                          principal: Principal = Depends(get_current_principal)):
    try:
        return await service.request_handoff(
            principal.user_id, conversation_id, req.reason_code, audit_id=req.audit_id,
        )
    except service.HandoffError as exc:
        _raise(exc)


@router.get("/api/conversations/{conversation_id}/handoff")
async def get_handoff(conversation_id: int, principal: Principal = Depends(get_current_principal)):
    try:
        result = await service.get_customer_handoff(principal.user_id, conversation_id)
        return result or {"handoff": None}
    except service.HandoffError as exc:
        _raise(exc)


@router.post("/api/conversations/{conversation_id}/handoffs/{handoff_id}/cancel")
async def cancel_handoff(conversation_id: int, handoff_id: int, req: HandoffCancelRequest,
                         principal: Principal = Depends(get_current_principal)):
    try:
        result = await service.cancel_handoff(
            principal.user_id, conversation_id, handoff_id, req.expected_version)
        return result
    except service.HandoffError as exc:
        _raise(exc)

