import logging

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy.exc import SQLAlchemyError

from app.graph import runtime
from app.auth.dependencies import Principal, get_current_principal
from app.graph.nodes import resolve_answer
from app.schemas.agent import AgentRequest, AgentResponse, ToolCallView, ToolResultView

logger = logging.getLogger(__name__)
router = APIRouter()


def _views_from_state(state):
    """从终态 messages 重建工具调用/结果轨迹(供评估/单测看模型选了什么工具)。"""
    calls, results = [], []
    for m in state.get("messages", []):
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                calls.append(ToolCallView(id=tc["id"], name=tc["name"], args=tc["args"]))
        elif isinstance(m, ToolMessage):
            results.append(ToolResultView(
                tool_call_id=m.tool_call_id, name=m.name or "", ok=(m.status != "error"),
                content=m.content))
    return calls, results


@router.post("/api/agent", response_model=AgentResponse)
async def run_agent(
    req: AgentRequest,
    principal: Principal = Depends(get_current_principal),
) -> AgentResponse:
    try:
        preflight = await runtime.preflight_turn(principal.user_id, req.conversation_id)
        if preflight["control_mode"] == "closed":
            raise HTTPException(status_code=409, detail={"code": "conversation_closed"})
        if preflight["control_mode"] == "bot":
            runtime.require_no_pending_confirmation(preflight)
        if req.client_message_id is None:
            out = await runtime.run_turn(
                principal.user_id, req.message, req.conversation_id
            )
        else:
            out = await runtime.run_turn(
                principal.user_id, req.message, req.conversation_id, req.client_message_id
            )
    except runtime.ConversationNotFound:
        raise HTTPException(status_code=404, detail="会话不存在")
    except runtime.PendingStateUnavailable as exc:
        raise HTTPException(status_code=503, detail={
            "code": "pending_state_unavailable",
            "message": "当前确认状态暂时无法读取，请稍后重试。",
        }) from exc
    except runtime.PendingConfirmationRequired as exc:
        raise HTTPException(status_code=409, detail={
            "code": "pending_confirmation",
            "kind": exc.payload.get("type", "unknown"),
            "message": "您有一张待处理的确认卡片，请先确认或取消后再继续提问。",
        }) from exc
    except HTTPException:
        raise
    except SQLAlchemyError:
        logger.exception("数据库错误 user_id=%s", principal.user_id)
        raise HTTPException(status_code=503, detail="数据库暂时不可用,请稍后重试")
    except Exception:
        logger.exception("图编排失败 user_id=%s", principal.user_id)
        raise HTTPException(status_code=502, detail="上游模型暂时不可用,请稍后重试")

    state = out["state"]
    calls, results = _views_from_state(state)
    return AgentResponse(
        conversation_id=out["conversation_id"],
        answer=resolve_answer(state),
        tool_calls=calls,
        tool_results=results,
        suggested_actions=runtime.dedup_actions(state.get("suggested_actions", [])),
        interrupt=out.get("interrupt"),
        service_mode=state.get("service_mode", "bot"),
        handoff_id=state.get("handoff_id"),
        message_id=state.get("message_id"),
    )
