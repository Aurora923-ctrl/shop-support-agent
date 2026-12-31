import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError

from app.graph import runtime
from app.auth.dependencies import Principal, get_current_principal
from app.schemas.chat import ChatRequest

logger = logging.getLogger(__name__)
router = APIRouter()


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _sse_error(message: str) -> AsyncIterator[str]:
    yield "event: error\n"
    yield _sse({"message": message})


@router.post("/api/chat")
async def chat(
    req: ChatRequest,
    principal: Principal = Depends(get_current_principal),
):
    try:
        preflight = await runtime.preflight_turn(principal.user_id, req.conversation_id)
    except runtime.ConversationNotFound:
        raise HTTPException(status_code=404, detail="会话不存在")
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="数据库暂时不可用,请稍后重试") from exc
    if preflight["control_mode"] == "closed":
        raise HTTPException(status_code=409, detail={"code": "conversation_closed"})
    if preflight["control_mode"] == "bot" and preflight.get("pending_status") == "unavailable":
        raise HTTPException(status_code=503, detail={
            "code": "pending_state_unavailable",
            "message": "当前确认状态暂时无法读取，请稍后重试。",
        })
    cancel_pending = (
        preflight["control_mode"] == "bot"
        and preflight.get("pending_status") == "present"
        and preflight.get("pending_interrupt") in {
            "select_order", "select_refund_item", "describe_refund_issue", "select_refund_case",
        }
        and req.message.strip().rstrip("。！! ") in {
            "取消", "取消退款", "取消申请", "取消退款申请", "取消查询", "先不退了", "算了", "不用了",
        }
    )
    if (preflight["control_mode"] == "bot"
            and preflight.get("pending_status", "none") == "present"):
        # LangGraph 语义:同 thread 新输入会丢弃挂起的确认卡。fail-closed:
        # 让用户先确认/取消挂起卡片,而不是悄悄作废它(加购/工单/退款选单都适用)。
        if not cancel_pending:
            raise HTTPException(status_code=409, detail={
                "code": "pending_confirmation",
                "kind": preflight.get("pending_interrupt") or "unknown",
                "message": "您有一张待处理的确认卡片,请先确认或取消后再继续提问。",
            })

    async def event_stream() -> AsyncIterator[str]:
        if cancel_pending and preflight.get("pending_status") == "present":
            stream = runtime.stream_resume(
                principal.user_id, req.conversation_id, {"cancelled": True},
                preflight["control_version"],
            )
        elif req.client_message_id is None:
            stream = runtime.stream_turn(
                principal.user_id, req.message, req.conversation_id)
        else:
            stream = runtime.stream_turn(
                principal.user_id, req.message, req.conversation_id, req.client_message_id)
        try:
            async for ev in stream:
                if ev["type"] == "tool":
                    yield _sse({"event": "tool", "name": ev["name"]})
                elif ev["type"] == "subagent_status":
                    yield _sse({"event": "subagent_status",
                                **{k: v for k, v in ev.items() if k != "type"}})
                elif ev["type"] == "delta":
                    yield _sse({"delta": ev["text"]})
                elif ev["type"] == "citations":
                    yield _sse({"event": "citations", "items": ev["items"]})
                elif ev["type"] == "interrupt":
                    # 负载透传(select_order 带 orders / confirm_ticket 带 preview),前端按 kind 分发
                    yield _sse({"event": "interrupt",
                                **{k: v for k, v in ev.items() if k != "type"}})
                elif ev["type"] == "actions":
                    yield _sse({"event": "actions", "items": ev["items"]})
                elif ev["type"] == "done":
                    yield _sse({
                        "event": "done", "conversation_id": ev["conversation_id"],
                        "run_id": ev.get("run_id"),
                        "control_version": ev.get("control_version"),
                    })
                elif ev["type"] == "handoff_interrupted":
                    yield _sse({"event": "handoff_interrupted",
                                "conversation_id": ev["conversation_id"]})
                elif ev["type"] == "handoff_message":
                    yield _sse({
                        "event": "handoff_message",
                        "message_id": ev["message_id"],
                        "handoff_id": ev.get("handoff_id"),
                        "control_mode": ev["control_mode"],
                    })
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
            for f in _sse_error("会话不存在"):
                yield f
            return
        except SQLAlchemyError:
            logger.exception("数据库错误 user_id=%s", principal.user_id)
            for f in _sse_error("数据库暂时不可用,请稍后重试"):
                yield f
            return
        except Exception:
            logger.exception("图编排失败 user_id=%s", principal.user_id)
            for f in _sse_error("上游模型暂时不可用,请稍后重试"):
                yield f
            return
        finally:
            await stream.aclose()
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
