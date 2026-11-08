"""模型重试的接线（离线：假模型，不联网）。"""

import asyncio

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from starforge.orchestration.agents import _build_middleware, _model_guard


class _FlakyChat(BaseChatModel):
    """前 `fail_times` 次调用抛 502，之后正常回一句话。"""

    fail_times: int = 0
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky"

    def bind_tools(self, tools, **kwargs):
        return self

    def _maybe_raise(self) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("502 Bad Gateway")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._maybe_raise()
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="好了"))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self._maybe_raise()
        yield ChatGenerationChunk(message=AIMessageChunk(content="好了"))


def test_guard_is_a_bounded_retry():
    """重试两次后仍失败要**抛**（不吞成一句错误文本冒充回答）。"""
    guard = _model_guard()
    assert [type(m) for m in guard] == [ModelRetryMiddleware]
    assert guard[0].max_retries == 2
    assert guard[0].on_failure == "error"


def test_every_agent_chain_carries_the_guard():
    """挂在 `_build_middleware` 上才算全员生效（专家、总指挥、记忆 agent）。"""
    for enable_search in (True, False):
        names = [type(m).__name__ for m in _build_middleware(enable_search, "researcher")]
        assert "ModelRetryMiddleware" in names, names


def test_a_transient_502_is_retried_not_surfaced():
    """一次抖动不该变成「这一部分没能查到结果」。"""
    model = _FlakyChat(fail_times=2)
    agent = create_agent(
        model=model, tools=[], middleware=_build_middleware(False, "retry_probe"),
    )
    out = asyncio.run(agent.ainvoke({"messages": [{"role": "user", "content": "你好"}]}))
    assert out["messages"][-1].content == "好了"
    assert model.calls == 3, f"应该重试到第 3 次成功，实际调用 {model.calls} 次"
