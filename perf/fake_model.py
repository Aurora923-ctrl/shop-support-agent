"""性能压测专用假模型与注入逻辑。

设计目标:
- 不触网、不花 token、可复现;延迟由环境变量控制,稳定可重复。
- 用确定性规则替代真实 LLM 的"判断"(任务分类、是否调工具),其余链路(SSE、LangGraph、
  工具引擎、Milvus 检索、MySQL 连接池)全部真实——这些才是压测要观察的对象。
- 通过 install_fake_model() 在 server 启动前替换 app.core.llm 的工厂,并处理
  `from app.core.llm import get_chat_model` 的直接绑定,不改动任何生产代码。

环境变量:
- PERF_LATENCY_MS: 每次模型调用的固定延迟(毫秒),默认 200。
- PERF_CHUNKS: 流式答复分块数(影响 SSE delta 条数),默认 4。
- PERF_CHUNK_MS: 分块之间的额外间隔(毫秒),默认 0,需要模拟真实吐字节奏时再调。
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from pydantic import PrivateAttr


# --------------------------------------------------------------------------- #
# 文本提取与确定性规则
# --------------------------------------------------------------------------- #
def extract_text(messages: list[BaseMessage]) -> str:
    parts: list[str] = []
    for m in messages:
        content = getattr(m, "content", None)
        if isinstance(content, str):
            parts.append(content)
    return " ".join(parts)


def extract_user_query(messages: list[BaseMessage]) -> str:
    """从渲染后的消息里提取用户真实 query。

    兼容两种形态:
    - prompt 渲染的 human 消息(带"用户这句话:"/"当前用户这句话:"/"用户问题:"标记),按标记取;
    - _agent_messages 里的真实消息(无标记),取最后一条非材料 HumanMessage 的 content。
    """
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            content = m.content if isinstance(m.content, str) else ""
            for marker in ("用户这句话:", "当前用户这句话:", "用户问题:"):
                if marker in content:
                    tail = content.split(marker, 1)[1]
                    return tail.strip()
    for m in reversed(messages):
        if isinstance(m, HumanMessage) and getattr(m, "id", None) != "turn-ctx":
            return m.content if isinstance(m.content, str) else ""
    return ""


def extract_runnable_text(x: Any) -> str:
    """兼容 structured 链路的输入:可能是渲染后的 messages、dict 或字符串。"""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        if x.get("query"):
            return str(x["query"])
        return " ".join(str(v) for v in x.values() if isinstance(v, str))
    if isinstance(x, (list, tuple)):
        return extract_user_query(x)
    # 真实链路 prompt | model 传入的是 ChatPromptValue,转成消息再提取
    if hasattr(x, "to_messages"):
        return extract_user_query(x.to_messages())
    return ""


def classify_route(text: str) -> str:
    """根据消息关键词确定性地给出路由类别(零延迟、可复现)。

    返回:
      - refund:   退款/退货(refund_flow)
      - order:    订单/物流(business 路,需工具查询)
      - other:    投诉/人工/闲聊等确定性旁路
      - knowledge:默认,商品咨询(knowledge 路)
    """
    if "退款" in text or "退货" in text:
        return "refund"
    if any(k in text for k in ("物流", "快递", "到哪", "发货", "送到", "运单", "订单")):
        return "order"
    if any(k in text for k in
           ("投诉", "转人工", "人工", "工单", "你好", "在吗", "谢谢", "您好")):
        return "other"
    return "knowledge"


FINAL_ANSWERS: dict[str, str] = {
    "order": "您的订单1001当前状态为已签收，金额899元，物流单号SF1001000001，商品为智能猫砂盆标准装。",
    "refund": "根据退换货政策并核对您的订单，该商品符合退款条件，我已为您准备退款申请，请在下方确认。",
    "knowledge": "关于您咨询的问题，智能猫砂盆安装时请先固定底座，再连接电源并按说明书配对，日常清理可直接抽出集便仓。",
    "other": "好的，我已记录您的需求，会有客服专员跟进处理，请稍候。",
}


def split_chunks(text: str, n: int) -> list[str]:
    n = max(1, min(n, len(text)))
    step = max(1, len(text) // n)
    return [text[i:i + step] for i in range(0, len(text), step)]


# --------------------------------------------------------------------------- #
# 假聊天模型
# --------------------------------------------------------------------------- #
class LatencyChatModel(BaseChatModel):
    """带固定延迟、可流式分块的假聊天模型。"""

    latency_ms: float = 200.0
    n_chunks: int = 4
    chunk_ms: float = 0.0
    model_name: str = "perf-fake"
    _bound_tools: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "perf_latency"

    def bind_tools(self, tools, *, tool_choice: str | None = None, **kwargs: Any):
        clone = self.model_copy()
        clone._bound_tools = list(tools)
        return clone

    def bind(self, **kwargs: Any):
        return self

    def _build_message(self, messages: list[BaseMessage]) -> AIMessage:
        query = extract_user_query(messages)
        # 非 Agent 调用(未绑定工具):返回用户原话,模拟无工具纯文本响应。
        if not self._bound_tools:
            return AIMessage(content=query)

        # 以下为 main_agent 上下文(已绑定工具)
        has_tool_message = any(isinstance(m, ToolMessage) for m in messages)
        route = classify_route(query)
        # 订单/物流路且工具尚未执行:先发起一次真实的 query_order(白名单单 1001 对所有账号放行)
        if not has_tool_message and route == "order":
            return AIMessage(
                content="我帮您查一下这笔订单的情况。",
                tool_calls=[{
                    "name": "query_order",
                    "args": {"order_id": "1001"},
                    "id": "call_perf_order_1",
                    "type": "tool_call",
                }],
            )
        return AIMessage(content=FINAL_ANSWERS[route])

    async def _emit_tokens(
        self, text: str, run_manager: AsyncCallbackManagerForLLMRun | None,
    ) -> None:
        if not text or run_manager is None:
            return
        for piece in split_chunks(text, self.n_chunks):
            if self.chunk_ms:
                await asyncio.sleep(self.chunk_ms / 1000.0)
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            await run_manager.on_llm_new_token(piece, chunk=chunk)

    # 同步路径(抽象方法,必须实现)
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        time.sleep(self.latency_ms / 1000.0)
        return ChatResult(generations=[ChatGeneration(
            message=self._build_message(messages))])

    # 异步一次性返回:graph 节点 main_agent 实际走 ainvoke
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        await asyncio.sleep(self.latency_ms / 1000.0)
        ai = self._build_message(messages)
        # 逐 token 触发回调,LangGraph stream_mode=messages 才能产生 delta 事件
        await self._emit_tokens(ai.content, run_manager)
        return ChatResult(generations=[ChatGeneration(message=ai)])

    # 异步流式
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ):
        # 固定延迟(模拟首 token 前的思考时间)
        await asyncio.sleep(self.latency_ms / 1000.0)
        ai = self._build_message(messages)

        # 先吐工具调用块:stream_mode 含 messages 时,框架走 _astream 再用
        # generate_from_stream 聚合,只有这里输出 tool_call_chunks,聚合后的
        # AIMessage 才带 tool_calls,ReAct 才会继续走 agent_tools
        for index, tc in enumerate(ai.tool_calls):
            tool_chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": tc["name"],
                            "args": json.dumps(tc["args"], ensure_ascii=False),
                            "id": tc["id"],
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                    ],
                )
            )
            if run_manager is not None:
                await run_manager.on_llm_new_token("", chunk=tool_chunk)
            yield tool_chunk

        # 再把正文分块吐出
        for piece in split_chunks(ai.content, self.n_chunks):
            if self.chunk_ms:
                await asyncio.sleep(self.chunk_ms / 1000.0)
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager is not None:
                await run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


# --------------------------------------------------------------------------- #
# 假 structured
# --------------------------------------------------------------------------- #
class FakeStructuredRunnable(Runnable):
    """模拟 llm.structured 返回的 runnable,按 schema 类型返回确定性预设对象。"""

    def __init__(self, schema: Any):
        self.schema = schema

    def _build(self, text: str) -> Any:
        name = getattr(self.schema, "__name__", "")
        if name == "TaskDecision":
            query = text
            if any(k in query for k in ("物流", "快递", "发货", "运单", "到哪", "送到")):
                task = "logistics_status_lookup"
            elif "订单" in query and any(k in query for k in ("状态", "查", "多少钱", "订单号")):
                task = "order_status_lookup"
            elif any(k in query for k in ("退款进度", "退款状态", "退款到哪")):
                task = "refund_status_lookup"
            elif any(k in query for k in ("申请退款", "我要退款", "帮我退", "退货")):
                task = "refund_application_prepare"
            elif "投诉" in query:
                task = "complaint"
            elif any(k in query for k in ("转人工", "找人工客服", "联系人工")):
                task = "transfer_human"
            elif any(k in query for k in ("建工单", "创建工单", "报修", "维修")):
                task = "create_ticket"
            elif any(k in query for k in ("推荐", "適合", "适合", "买什么", "想买")):
                task = "product_recommendation"
            elif any(k in query for k in ("你好", "您好", "在吗", "谢谢")):
                task = "chitchat"
            else:
                task = "product_knowledge"
            order_id = "1001" if task in {"order_status_lookup", "logistics_status_lookup"} else None
            return self.schema(task=task, order_id=order_id,
                               entities={"order_id": order_id} if order_id else {})
        if name == "_Rewrite":
            return self.schema(standard=text, expanded=[])
        if name == "_Expanded":
            return self.schema(queries=[text, text + " 相关说明", text + " 常见问题"])
        if name == "_Check":
            return self.schema(useful=True, reason="证据充分")
        if name == "_Summary":
            return self.schema(summary="对话内容摘要")
        try:
            return self.schema()
        except Exception:
            return self.schema.model_construct()

    def invoke(self, x: Any, config=None, **kwargs: Any) -> Any:
        return self._build(extract_runnable_text(x))

    async def ainvoke(self, x: Any, config=None, **kwargs: Any) -> Any:
        return self._build(extract_runnable_text(x))


# --------------------------------------------------------------------------- #
# 工厂替身与注入
# --------------------------------------------------------------------------- #
def fake_get_chat_model(
    streaming: bool = False,
    model: str | None = None,
    temperature: float | None = None,
    slot: str = "chat",
    cacheable: bool = False,
) -> LatencyChatModel:
    return LatencyChatModel(
        latency_ms=float(os.getenv("PERF_LATENCY_MS", "200")),
        n_chunks=int(os.getenv("PERF_CHUNKS", "4")),
        chunk_ms=float(os.getenv("PERF_CHUNK_MS", "0")),
    )


def fake_structured(
    schema: Any,
    *,
    model: str | None = None,
    streaming: bool = True,
    temperature: float | None = None,
    slot: str = "chat",
) -> FakeStructuredRunnable:
    return FakeStructuredRunnable(schema)


# --------------------------------------------------------------------------- #
# 假嵌入 / 假重排(把第三方远程云服务也替换成本地确定性调用)
# --------------------------------------------------------------------------- #
# 维度必须匹配 Milvus collection 的 DIM(app.kb.milvus_client.DIM = 1024,bge-m3)
_FAKE_DIM = 1024


async def fake_embed_texts(texts: list[str]) -> list[list[float]]:
    """返回确定性的本地假向量,不发任何网络请求。

    压测只验证"向量检索这条链路在并发下能不能跑通",不关心召回相关性,
    所以用全 0 向量即可;真实相关性由评估集/功能测试负责,不在压测范围。
    """
    return [[0.0] * _FAKE_DIM for _item in texts]


async def fake_embed_query(text: str) -> list[float]:
    return (await fake_embed_texts([text]))[0]


async def fake_rerank(
    query: str, docs: list[str], top_n: int | None = None,
) -> list[tuple[int, float]]:
    """假重排:保持原始顺序、给固定相关性分,不调远程 /rerank。"""
    limit = min(top_n or len(docs), len(docs))
    return [(index, 1.0) for index in range(limit)]


def install_fake_model() -> list[str]:
    """替换 app.core.llm 工厂并覆盖所有直接绑定 get_chat_model 的模块。

    必须在 app 接受任何请求前调用(在 perf 启动入口最前面执行)。
    同时把嵌入/重排替换为本地假实现,使压测零第三方远程依赖、可复现。
    """
    import app.core.llm as llm  # noqa: WPS433

    original = llm.get_chat_model
    llm.get_chat_model = fake_get_chat_model
    llm.structured = fake_structured

    # 替换嵌入/重排:retrieval 通过 `from app.core import embeddings, rerank` 后
    # 以模块属性访问,这里改模块属性即可覆盖调用点
    import app.core.embeddings as emb_mod  # noqa: WPS433
    import app.core.rerank as rerank_mod  # noqa: WPS433
    emb_mod.embed_texts = fake_embed_texts
    emb_mod.embed_query = fake_embed_query
    rerank_mod.rerank = fake_rerank

    replaced: list[str] = []
    for module_name, module in list(sys.modules.items()):
        if module is None:
            continue
        try:
            bound = getattr(module, "get_chat_model", None)
        except Exception:
            # 懒加载模块(如 transformers)探测属性可能触发额外导入甚至报错,跳过即可
            continue
        if bound is original:
            setattr(module, "get_chat_model", fake_get_chat_model)
            replaced.append(module_name)
    return replaced
