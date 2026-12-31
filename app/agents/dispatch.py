"""多 Agent 并发派发节点（LangGraph Send API Fan-out）。"""
from __future__ import annotations

from langgraph.types import Send

from app.config import settings


async def dispatch_node(state: dict) -> dict:
    """记录本轮并发派发元数据，不修改业务状态。"""
    tasks = list(state.get("multi_agent_tasks") or [])[:settings.multi_agent_max_parallel]
    return {
        "trace": {
            "multi_agent": {
                "dispatched_count": len(tasks),
                "domains": [t.get("domain") for t in tasks],
            }
        }
    }


def fan_out_sends(state: dict) -> list[Send] | str:
    """将多意图子任务并发扇出到 run_specialist；异常空列表时兜底直达 synthesize_reports。"""
    tasks = list(state.get("multi_agent_tasks") or [])[:settings.multi_agent_max_parallel]
    if not tasks:
        return "synthesize_reports"
    user_id = str(state.get("user_id") or "")
    conversation_id = int(state.get("conversation_id") or 0)
    user_memory_profile = str(state.get("user_memory_profile") or "")

    return [
        Send(
            "run_specialist",
            {
                "specialist_task": task,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_memory_profile": user_memory_profile,
            },
        )
        for task in tasks
    ]
