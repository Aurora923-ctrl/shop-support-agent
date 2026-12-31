"""验收配套:会话列表 + 历史消息回载(只读,前端多会话切换用)。"""
from fastapi import APIRouter, Depends, HTTPException

from app.auth.dependencies import Principal, get_current_principal
from app.core import handoff_application
from app.db import repository
from app.graph import runtime

router = APIRouter()


@router.get("/api/conversations")
async def list_conversations(
    principal: Principal = Depends(get_current_principal),
):
    items = await repository.list_conversations(principal.user_id)
    return {"items": items}


@router.get("/api/conversations/{conversation_id}/messages")
async def list_messages(
    conversation_id: int,
    after_id: int = 0,
    limit: int = 100,
    principal: Principal = Depends(get_current_principal),
):
    conv = await repository.get_conversation(conversation_id)
    if conv is None or conv.user_id != principal.user_id:
        raise HTTPException(status_code=404, detail="会话不存在")
    if after_id or getattr(conv, "control_mode", "bot") != "bot":
        return await handoff_application.get_customer_messages(
            principal.user_id, conversation_id, after_id, limit,
        )
    msgs = await repository.list_dialog_messages(conversation_id)
    # 挂起确认卡恢复：bot 模式下把 pending interrupt 负载随历史一并返回，
    # 前端据此重建卡片，避免刷新后被 409 pending_confirmation 拦住却无卡可点。
    pending = await runtime.get_pending_interrupt(principal.user_id, conversation_id)
    pending_interrupt = None
    if pending:
        pending_interrupt = {"kind": pending.get("type", "")}
        for key in ("orders", "preview", "items", "item", "prefill", "message", "cases"):
            if pending.get(key) is not None:
                pending_interrupt[key] = pending[key]
    return {"items": [
        {"role": m.role, "content": m.content or "",
         "id": getattr(m, "id", None),
         "sender_type": getattr(m, "sender_type", "customer"),
         "sender_user_id": getattr(m, "sender_user_id", None),
         "is_partial": bool(getattr(m, "is_partial", False)),
         "created_at": (m.created_at.isoformat()
                        if getattr(m, "created_at", None) else None)}
        for m in msgs
    ], "control_mode": getattr(conv, "control_mode", "bot"),
        "control_version": getattr(conv, "control_version", 0),
        "handoff": None,
        "pending_interrupt": pending_interrupt}
