from fastapi import APIRouter, Depends, HTTPException

from app.auth.dependencies import Principal, require_support
from app.core import handoff_application as service
from app.schemas.handoff import HandoffCloseRequest, SupportClaimRequest, SupportMessageRequest

router = APIRouter()


def _raise(exc: service.HandoffError):
    raise HTTPException(status_code=exc.status, detail={"code": exc.code})


@router.get("/api/support/handoffs")
async def list_handoffs(scope: str = "queue", principal: Principal = Depends(require_support)):
    if scope not in {"queue", "mine"}:
        raise HTTPException(status_code=400, detail={"code": "invalid_scope"})
    return {"items": await service.list_queue(principal.user_id if scope == "mine" else None)}


@router.post("/api/support/handoffs/{handoff_id}/claim")
async def claim_handoff(handoff_id: int, req: SupportClaimRequest,
                        principal: Principal = Depends(require_support)):
    try:
        return await service.claim_handoff(principal.user_id, handoff_id, req.expected_version)
    except service.HandoffError as exc:
        _raise(exc)


@router.get("/api/support/handoffs/{handoff_id}")
async def get_handoff(handoff_id: int, after_id: int = 0, limit: int = 100,
                      principal: Principal = Depends(require_support)):
    try:
        task, messages = await service.get_support_handoff(
            principal.user_id, handoff_id, after_id=after_id, limit=limit,
        )
        return {"handoff": task, "messages": messages}
    except service.HandoffError as exc:
        _raise(exc)


@router.get("/api/support/handoffs/{handoff_id}/messages")
async def get_messages(handoff_id: int, after_id: int = 0, limit: int = 100,
                       principal: Principal = Depends(require_support)):
    try:
        handoff, messages = await service.get_support_handoff(
            principal.user_id, handoff_id, after_id=after_id, limit=limit,
        )
        return {"items": messages, "handoff": handoff}
    except service.HandoffError as exc:
        _raise(exc)


@router.post("/api/support/handoffs/{handoff_id}/messages")
async def send_message(handoff_id: int, req: SupportMessageRequest,
                       principal: Principal = Depends(require_support)):
    try:
        return await service.append_agent_message(
            principal.user_id, handoff_id, req.client_message_id,
            req.content, req.expected_version)
    except service.HandoffError as exc:
        _raise(exc)


@router.post("/api/support/handoffs/{handoff_id}/summary")
async def generate_summary(handoff_id: int,
                           principal: Principal = Depends(require_support)):
    try:
        return await service.generate_support_summary(principal.user_id, handoff_id)
    except service.HandoffError as exc:
        _raise(exc)


@router.post("/api/support/handoffs/{handoff_id}/close")
async def close_handoff(handoff_id: int, req: HandoffCloseRequest,
                        principal: Principal = Depends(require_support)):
    try:
        return await service.close_handoff(
            principal.user_id, handoff_id, req.resolution_code,
            req.resolution_note, req.expected_version)
    except service.HandoffError as exc:
        _raise(exc)

