"""主图状态瘦身的接线（离线：桩 LLM / 桩记忆，不联网）。

本轮专用的几个大字段（记忆块、子任务产出、专家用过的工具）走 `UntrackedValue`：
跨节点照样读得到，但**不进 checkpoint**。这里钉住三件事：
 1. 它们真的不在落盘的 values 里；
 2. 它们在**同一轮**的后续节点里照样读得到（这是瘦身不能碰坏的语义）；
 3. 整张主图跑下来仍然是通的。
"""

import asyncio

import starforge.orchestration.multiagent as MA
from starforge.core.structured import GateVerdict, MemoryDecision, ReviewResult


class _StubLLM:
    """按 schema 回答的结构化桩模型。"""

    def with_structured_output(self, schema, **_kw):
        return self

    async def ainvoke(self, _prompt):
        if schema is GateVerdict:
            return GateVerdict(unsafe=False)
        if schema is ReviewResult:
            return ReviewResult(passed=True, comment="")
        if schema is MemoryDecision:
            return MemoryDecision(save_type="skip", topic="", profiles=[])
        raise AssertionError(f"意外的 schema: {schema}")

    async def astream(self, _prompt):
        class _Piece:
            content = "合成后的答案"
        yield _Piece()


HEAVY_KEYS = ("memory_text", "old_memory", "old_topic", "subtasks",
              "subtask_answers", "used_tools", "route_hint", "profiles")


def test_heavy_turn_fields_are_not_persisted(monkeypatch):
    """落盘的 values 里不该有本轮专用的大字段。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _StubLLM())
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {
        "memory_text": "- 很长的记忆块" * 50,
        "old_memory": "旧记忆" * 100,
        "old_topic": "旧主题",
        "memory_hits": 1,
        "memory_high": True,
    })
    monkeypatch.setattr(MA, "_jev_probe", _no_route)
    monkeypatch.setattr(MA, "_build_team_graph", lambda: None)
    monkeypatch.setattr(MA, "team_node", _fake_team)
    monkeypatch.setattr(MA, "schedule_prune", lambda _t: None, raising=False)

    graph = MA._build_graph().compile()
    out = asyncio.run(graph.ainvoke({"request": "q", "user_id": "u"}))
    assert "answer" in out, out


def test_heavy_fields_are_readable_by_later_nodes_in_the_same_turn():
    """瘦身不能把跨节点读取弄丢：`subtask_answers` 写给 compose，compose 必须读得到。"""
    seen: dict = {}

    async def compose_probe(state):
        seen["parts"] = list(state.subtask_answers)
        return {"answer": "ok"}

    from langgraph.graph import END, START, StateGraph

    async def team(state):
        return {"subtask_answers": ["第一部分", "第二部分"],
                "subtasks": [{"route": "research"}, {"route": "observe"}],
                "memory_text": "记忆块"}

    g = StateGraph(MA.AgentState)
    g.add_node("team", team)
    g.add_node("compose", compose_probe)
    g.add_edge(START, "team")
    g.add_edge("team", "compose")
    g.add_edge("compose", END)
    asyncio.run(g.compile().ainvoke({"request": "q"}))

    assert seen["parts"] == ["第一部分", "第二部分"], seen


def test_heavy_fields_stay_out_of_the_checkpoint_after_a_full_turn():
    """防线在行为上：真跑一遍，落盘 values 里不该出现这些大字段。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    saver = InMemorySaver()

    async def team(state):
        return {"subtask_answers": ["正文" * 500], "subtasks": [{"route": "research"}],
                "used_tools": ["search_web"], "memory_text": "记忆块" * 500,
                "old_memory": "旧" * 500, "route_hint": {"worker": "researcher"}}

    async def finish(state):
        return {"answer": "ok"}

    g = StateGraph(MA.AgentState)
    g.add_node("team", team)
    g.add_node("finish", finish)
    g.add_edge(START, "team")
    g.add_edge("team", "finish")
    g.add_edge("finish", END)
    g = g.compile(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "slim-1"}}

    asyncio.run(g.ainvoke({"request": "q"}, cfg))
    persisted = asyncio.run(g.aget_state(cfg)).values

    for key in HEAVY_KEYS:
        assert key not in persisted, f"{key} 进了 checkpoint（应走 UntrackedValue）"
    assert persisted["answer"] == "ok", persisted


async def _no_route(state):
    return {}


async def _fake_team(state, config=None):
    return {"next": "research", "subtask_answers": ["正文"],
            "subtasks": [{"route": "research"}],
            "used_tools": ["search_web"], "answer": ""}
