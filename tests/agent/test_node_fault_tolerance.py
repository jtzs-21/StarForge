"""节点级容错与工具错误的接线（离线：桩 LLM / 桩工具，不联网）。"""

import asyncio

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

import starforge.orchestration.multiagent as MA
from starforge.orchestration.agents import _build_middleware


class _Scripted(BaseChatModel):
    """按脚本依次吐消息；支持 bind_tools。"""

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


# ── 工具异常转成模型可见的错误，而不是中断整位专家 ────────────────────────

@tool
def _explode(x: str) -> str:
    """总是抛。"""
    raise RuntimeError("内部实现细节不该外泄")


def test_a_raising_tool_becomes_an_error_message_not_a_dead_expert():
    """工具抛异常 → 模型收到一条 error 文本，能自己改参数重试（而不是整轮判失败）。"""
    agent = create_agent(
        model=_Scripted(script=[
            AIMessage(content="", tool_calls=[
                {"name": "_explode", "args": {"x": "1"}, "id": "c1"}]),
            AIMessage(content="明白了，我换个方式。"),
        ]),
        tools=[_explode],
        middleware=_build_middleware(False, "probe_tool_error"),
    )
    out = asyncio.run(agent.ainvoke({"messages": [{"role": "user", "content": "go"}]}))

    tool_msgs = [m for m in out["messages"] if getattr(m, "type", "") == "tool"]
    assert tool_msgs, "工具异常把整位专家打断了，模型根本没拿到回执"
    assert "RuntimeError" in tool_msgs[0].content, tool_msgs[0].content
    # 细节不外泄：只报类型，不把内部消息塞给模型
    assert "内部实现细节" not in tool_msgs[0].content, tool_msgs[0].content


def test_every_expert_chain_carries_tool_error_and_context_editing():
    """两条链（搜索/非搜索）都要挂 ToolError；搜索链还要清旧工具结果。"""
    names = [type(m).__name__ for m in _build_middleware(True, "researcher")]
    assert "ToolErrorMiddleware" in names, names
    assert "ContextEditingMiddleware" in names, names

    names = [type(m).__name__ for m in _build_middleware(False, "chatbot")]
    assert "ToolErrorMiddleware" in names, names


# ── 团队节点的超时 ────────────────────────────────────────────────────────

def test_team_node_has_run_and_idle_timeouts():
    """团队卡死不能吃满整轮：run 卡总预算，idle 卡"很久没动静"。"""
    from starforge.config import settings

    g = MA._build_graph()
    tp = g.nodes["team"].timeout
    assert tp is not None, "团队节点没有超时策略"
    assert tp.run_timeout == settings.answer_deadline_seconds
    assert tp.idle_timeout == settings.team_idle_timeout_seconds


def test_a_hanging_team_node_is_cut_off_by_the_idle_timeout(monkeypatch):
    """真跑一遍：团队节点不出字 → 被 idle 超时掐掉，而不是一直等。"""
    monkeypatch.setattr(MA.settings, "team_idle_timeout_seconds", 0.2)
    monkeypatch.setattr(MA.settings, "answer_deadline_seconds", 5.0)
    # 换掉团队节点：只睡不产出
    monkeypatch.setattr(MA, "_build_team_graph", lambda: None)
    monkeypatch.setattr(MA, "team_node", _hang)

    async def go():
        g = _build_tiny_graph()
        try:
            await g.ainvoke({"request": "q"})
            return "no-timeout"
        except Exception as exc:
            return type(exc).__name__

    assert asyncio.run(go()) == "NodeTimeoutError"


async def _hang(state, config=None):
    await asyncio.sleep(30)


def _build_tiny_graph():
    """只含一个会挂住的 team 节点 —— 专门测超时接线。"""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import TimeoutPolicy

    g = StateGraph(MA.AgentState)
    g.add_node("team", _hang, timeout=TimeoutPolicy(idle_timeout=0.2))
    g.add_edge(START, "team")
    g.add_edge("team", END)
    return g.compile()


# ── 合成失败要有兜底，而不是整轮没答案 ────────────────────────────────────

def test_compose_failure_falls_back_to_concatenated_parts():
    """合成 LLM 挂掉时退回各部分的直接拼接 —— 用户至少拿到内容。"""
    from langgraph.errors import NodeError

    state = MA.AgentState(request="木星和小行星",
                          subtask_answers=["第一部分正文", "第二部分正文"])
    err = NodeError(node="compose", error=RuntimeError("模型超时"))
    cmd = asyncio.run(MA._compose_fallback(state, err))

    assert cmd.goto == "memory_postprocess", cmd.goto
    assert "第一部分正文" in cmd.update["answer"], cmd.update
    assert "第二部分正文" in cmd.update["answer"], cmd.update


def test_compose_fallback_never_returns_an_empty_answer():
    """什么都不剩时也要给一句可读的话，不能是空串。"""
    from langgraph.errors import NodeError

    state = MA.AgentState(request="q", subtask_answers=[], answer="")
    cmd = asyncio.run(MA._compose_fallback(state, NodeError(node="compose",
                                                           error=RuntimeError("x"))))
    assert cmd.update["answer"].strip(), "兜底文案是空的"


def test_compose_node_is_wired_to_that_fallback():
    """接线核对：compose 节点真的挂了这个 error_handler。"""
    g = MA._build_graph()
    assert g.nodes["compose"].error_handler_node, "compose 没挂 error_handler"
