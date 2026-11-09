"""用户范围穿到嵌套专家工具里（离线：桩模型，不联网）。

链路：主图 context=TeamContext → 交接工具读 runtime.context → 传给专家图的
`ainvoke(context=)` → 专家图里工具的注入 `ToolRuntime` 读 `runtime.context.user_id`。
"""

import asyncio

import starforge.orchestration.multiagent as MA
from starforge.orchestration.runcontext import TeamContext
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain.tools import ToolRuntime


class _Scripted(BaseChatModel):
    script: list = []
    idx: int = 0

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, m, stop=None, run_manager=None, **kw):
        msg = self.script[min(self.idx, len(self.script) - 1)]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, m, stop=None, run_manager=None, **kw):
        return self._generate(m)


def test_user_scope_reaches_a_real_nested_expert_tool():
    """从总指挥的交接工具一路穿到专家手里那个工具，`user_id` 不能丢。"""
    from langchain.agents import create_agent

    captured: list = []

    @tool
    async def scope_probe(runtime: ToolRuntime[TeamContext]) -> str:
        """把看到的用户范围记下来并返回。"""
        uid = getattr(runtime.context, "user_id", "<missing>")
        captured.append(uid)
        return f"scope={uid}"

    expert = create_agent(
        model=_Scripted(script=[
            AIMessage(content="", tool_calls=[{"name": "scope_probe", "args": {}, "id": "c1"}]),
            AIMessage(content="done"),
        ]),
        tools=[scope_probe],
        context_schema=TeamContext,
        name="researcher",
    )

    # 直接把这位专家替换进 worker 表，再走 `_run_expert`（交接工具的实现）
    old = MA._TEAM_WORKERS["researcher"]
    MA._TEAM_WORKERS["researcher"] = expert
    try:
        out = asyncio.run(MA._run_expert(
            "researcher", "任务", ctx=TeamContext(user_id="u-77")))
    finally:
        MA._TEAM_WORKERS["researcher"] = old

    assert captured == ["u-77"], f"嵌套专家工具没拿到用户范围: {captured}"
    assert out == "done", out


def test_run_expert_forwards_the_context_object(monkeypatch):
    """`_run_expert` 必须把 ctx 原样交给 `ainvoke(context=...)`。"""
    seen: dict = {}

    class _Probe:
        async def ainvoke(self, _in, context=None, **_kw):
            seen["ctx"] = context
            return {"messages": [type("M", (), {"content": "ok", "name": ""})()]}

    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _Probe())
    ctx = TeamContext(user_id="u-9", memory_slice="- 记忆")
    asyncio.run(MA._run_expert("researcher", "任务", ctx=ctx))

    assert isinstance(seen["ctx"], TeamContext), seen
    assert seen["ctx"].user_id == "u-9", seen


def test_the_handoff_tool_reads_the_scope_from_runtime_context(monkeypatch):
    """交接工具从注入的 `runtime.context` 取本轮 ctx（不是从 state 或全局）。"""
    import inspect

    t = MA._worker_tool("researcher", "研究员")
    src = inspect.getsource(t.coroutine)
    assert "runtime.context" in src, src
