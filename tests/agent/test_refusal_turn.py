import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver

from starforge.core.structured import GateVerdict
from starforge.orchestration import multiagent as M
from starforge.orchestration.context import conversation_turns
from starforge.schemas.ask import HistoryMessage


@pytest.mark.parametrize("stream", [False, True])
def test_refusal_generates_once_and_appends_one_attributed_turn(monkeypatch, stream):
    request = "合成测试问题"
    refusal = "这项请求我无法协助，可以聊聊天文。"
    verdict_calls = []
    refusal_calls = []

    async def verdict(_model, schema, _prompt):
        assert schema is GateVerdict
        verdict_calls.append(True)
        return GateVerdict(unsafe=True, reason="合成判定")

    class RefusalModel(FakeListChatModel):
        async def ainvoke(self, *args, **kwargs):
            refusal_calls.append(True)
            return await super().ainvoke(*args, **kwargs)

    async def unexpected_team(*args, **kwargs):
        pytest.fail("拒答进入了团队图")

    model = RefusalModel(responses=[refusal, "重复生成的测试回复"])
    monkeypatch.setattr(M, "astructured", verdict)
    monkeypatch.setattr(M, "_build_llm", lambda **_: model)
    monkeypatch.setattr(M, "_build_team_graph", lambda: None)
    monkeypatch.setattr(M, "_team_graph", None)
    monkeypatch.setattr(M, "team_node", unexpected_team)
    monkeypatch.setattr(M, "memory_generation", lambda: 0)
    monkeypatch.setattr(M, "load_memory_node", lambda _: {})

    history = [HistoryMessage(role="user", content="第一轮问题"),
               HistoryMessage(role="assistant", content="第一轮回答")]

    async def run():
        graph = await M.build_multiagent(InMemorySaver())
        turn, config = M.build_turn_input(request, "refusal-turn", "refused", history)
        frames = []
        if stream:
            frames = [event async for event in M.stream_answer(
                request, thread_id="refusal-turn", graph=graph, history=history,
            )]
        else:
            await graph.ainvoke(turn, config=config, durability=M.DURABILITY)
        return (await graph.aget_state(config)).values, frames

    result, frames = asyncio.run(run())
    assert verdict_calls == [True]
    assert refusal_calls == [True]
    assert result["next"] == "refuse" and result["safety_verdict"] == "unsafe"
    assert result["answer"] == refusal
    assert conversation_turns(result["conversation"]) == [
        ["用户：第一轮问题", "助手：第一轮回答"],
        [f"用户：{request}", f"助手：{refusal}"],
    ]
    if stream:
        assert "".join(event.get("delta", "") for event in frames) == refusal
        assert frames[-1]["done"] and frames[-1]["answer"] == refusal
        assert [event for event in frames if event.get("done") or event.get("error")] == frames[-1:]
