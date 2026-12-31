import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError

from app.auth.dependencies import Principal, get_current_principal
from app.graph import runtime
from app.schemas.actions import ResumeRequest

logger = logging.getLogger(__name__)
router = APIRouter()


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/api/actions/resume")
async def resume_action(
    req: ResumeRequest,
    principal: Principal = Depends(get_current_principal),
):
    """中断续跑(SSE,事件与 /api/chat 同构):订单选择器点选回 order_id;
    工单预览卡回 confirmed(resume 值为 {"confirmed": bool},确定性工单节点按此放行/拒绝)。"""
    choices = (req.order_id, req.order_item_id, req.refund_description,
               req.confirmed, req.refund_case_id)
    if sum(v is not None for v in choices) + int(req.cancel) != 1:
        raise HTTPException(status_code=400, detail="必须且只能传一个选择、确认或取消动作")
    if req.cancel:
        resume_value = {"cancelled": True}
    elif req.refund_case_id is not None:
        resume_value = {"refund_case_id": req.refund_case_id}
    elif req.order_item_id is not None:
        resume_value = {"order_item_id": req.order_item_id}
    elif req.refund_description is not None:
        resume_value = {"refund_description": req.refund_description.strip()}
    else:
        resume_value = req.order_id if req.order_id is not None else {"confirmed": req.confirmed}
    try:
        preflight = await runtime.preflight_turn(principal.user_id, req.conversation_id)
    except runtime.ConversationNotFound:
        raise HTTPException(status_code=404, detail="会话不存在")
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="数据库暂时不可用,请稍后重试") from exc
    if preflight.get("pending_status") == "unavailable":
        raise HTTPException(status_code=503, detail={
            "code": "pending_state_unavailable",
            "message": "当前确认状态暂时无法读取，请稍后重试。",
        })
    if preflight["control_mode"] != "bot":
        raise HTTPException(status_code=409, detail={"code": "conversation_controlled"})
    if preflight.get("pending_status", "none") != "present":
        if req.confirmed is True:
            recovered = await runtime.recover_ticket_confirmation(
                principal.user_id, req.conversation_id,
            )
            if recovered is not None:
                async def recovery_stream():
                    yield _sse({"delta": recovered["answer"]})
                    yield _sse({
                        "event": "done",
                        "conversation_id": req.conversation_id,
                        "control_version": preflight["control_version"],
                    })
                    yield "data: [DONE]\n\n"

                return StreamingResponse(recovery_stream(), media_type="text/event-stream")
        raise HTTPException(status_code=409, detail={"code": "no_pending_confirmation"})
    pending_kind = preflight.get("pending_interrupt") or "unknown"
    expected_choice = {
        "select_order": req.order_id,
        "select_refund_item": req.order_item_id,
        "describe_refund_issue": req.refund_description,
        "select_refund_case": req.refund_case_id,
        "confirm_ticket": req.confirmed,
        "confirm_cart": req.confirmed,
    }.get(pending_kind)
    cancellable = pending_kind in {
        "select_order", "select_refund_item", "describe_refund_issue", "select_refund_case",
    }
    if (req.cancel and not cancellable) or (not req.cancel and expected_choice is None):
        raise HTTPException(status_code=409, detail={
            "code": "pending_confirmation_mismatch", "kind": pending_kind,
        })
    if preflight["control_version"] != req.control_version:
        raise HTTPException(status_code=409, detail={"code": "stale_control_version"})

    async def event_stream() -> AsyncIterator[str]:
        stream = runtime.stream_resume(
            principal.user_id, req.conversation_id, resume_value,
            req.control_version)
        try:
            async for ev in stream:
                if ev["type"] == "tool":
                    yield _sse({"event": "tool", "name": ev["name"]})
                elif ev["type"] == "delta":
                    yield _sse({"delta": ev["text"]})
                elif ev["type"] == "citations":
                    yield _sse({"event": "citations", "items": ev["items"]})
                elif ev["type"] == "actions":
                    yield _sse({"event": "actions", "items": ev["items"]})
                elif ev["type"] == "interrupt":
                    yield _sse({"event": "interrupt",
                                **{k: v for k, v in ev.items() if k != "type"}})
                elif ev["type"] == "done":
                    yield _sse({
                        "event": "done", "conversation_id": ev["conversation_id"],
                        "control_version": ev.get("control_version"),
                    })
                elif ev["type"] == "handoff_interrupted":
                    yield _sse({"event": "handoff_interrupted",
                                "conversation_id": ev["conversation_id"]})
                elif ev["type"] == "partial_error":
                    yield "event: error\n"
                    yield _sse({
                        "message": "回答中断，以上内容不完整。",
                        "partial": True,
                        "saved": ev["saved"],
                        "conversation_id": ev["conversation_id"],
                    })
                    return
        except runtime.ConversationNotFound:
            yield "event: error\n"
            yield _sse({"message": "会话不存在"})
            return
        except Exception:
            logger.exception("续跑失败 conv=%s", req.conversation_id)
            yield "event: error\n"
            yield _sse({"message": "上游暂时不可用,请稍后重试"})
            return
        finally:
            await stream.aclose()
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
