"""脚本化假聊天模型：L1 确定性回归的核心。

按调用次数依次返回预设的 AIMessage，全程不触网、不花 token，同一份脚本跑任意次
结果完全一致，因此可以作为 PR 门禁。bind_tools / bind 模拟 ChatOpenAI 的链式调用、
返回自身；ainvoke 消费脚本里的下一条消息，并记录每次入参供断言。
"""
from langchain_core.messages import AIMessage


class ScriptedChatModel:
    def __init__(self, script: list[AIMessage]):
        self._script = list(script)
        self.calls = 0
        self.invocations: list = []

    def bind_tools(self, tools):
        return self

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None):
        self.invocations.append(messages)
        # 脚本耗尽时回最后一条，避免越界；正常用例应让脚本步数与 ReAct 步数匹配。
        if self.calls >= len(self._script):
            return self._script[-1]
        message = self._script[self.calls]
        self.calls += 1
        return message
