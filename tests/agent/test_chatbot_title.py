"""原生标题的协议适配与首次会话范围；不访问外部接口。"""

import asyncio

from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from starforge.orchestration.chatbot_model import ChatbotDeepSeek, session_title, with_session_title
from starforge.orchestration import multiagent as M


def model():
    return ChatbotDeepSeek(model="deepseek-flash", api_key="unit-test",
                          extra_body={"thinking": {"type": "disabled"}})


def test_native_title_survives_stream_and_nonstream_conversion():
    client = model()
    chunk = {"id": "title-test", "model": "deepseek-flash", "choices": [
        {"index": 0, "delta": {"content": "", "title": "木星的卫星"}, "finish_reason": "stop"}]}
    converted = client._convert_chunk_to_generation_chunk(chunk, AIMessageChunk, None)
    assert session_title(converted.message) == "木星的卫星"
    assert converted.message.content == ""
    response = {"id": "title-test", "model": "deepseek-flash", "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "正文", "title": "木星的卫星"},
         "finish_reason": "stop"}]}
    message = client._create_chat_result(response).generations[0].message
    assert session_title(message) == "木星的卫星" and message.content == "正文"


def test_title_configuration_is_local_to_compatible_worker_request():
    client = model()
    assert with_session_title(client, False) is client
    titled = with_session_title(client, True)
    assert titled is not client
    assert "title" not in client.extra_body
    assert titled.extra_body == {"thinking": {"type": "disabled"}, "title": {"enabled": True}}
    prefix = lambda *_: [HumanMessage(content="本轮任务")]
    request = ModelRequest(model=client, messages=[], tools=[], state={"generate_title": True})
    changed = M._TeamContext(prefix)._rewrite(request)
    assert changed.model.extra_body["title"]["enabled"]
    refused = M._TeamContext(M._prefix_refuse)._rewrite(request)
    assert "title" not in refused.model.extra_body
    assert with_session_title(client, True, has_tools=True) is client
    other_model = client.model_copy(update={"model_name": "deepseek-v4-pro"})
    assert with_session_title(other_model, True) is other_model


def test_only_final_worker_title_is_collected(monkeypatch):
    class Worker:
        async def ainvoke(self, state, **kwargs):
            assert state["generate_title"]
            return {"messages": [
                AIMessage(content="", additional_kwargs={"session_title": "工具调用的标题"},
                          tool_calls=[{"name": "get_date_info", "args": {}, "id": "one"}]),
                AIMessage(content="正文", additional_kwargs={"session_title": "最终标题"})]}

    monkeypatch.setattr(M, "_TEAM_WORKERS", {"researcher": Worker()})
    ctx = M.TeamContext(generate_title=True)
    assert asyncio.run(M._run_expert("researcher", "问题", ctx=ctx)) == "正文"
    assert ctx.titles == ["最终标题"]


def test_compound_answer_uses_synthesis_title(monkeypatch):
    class Model:
        async def astream(self, prompt):
            yield AIMessageChunk(content="合并后的正文")
            yield AIMessageChunk(content="", additional_kwargs={"session_title": "火星与金星"})

    monkeypatch.setattr(M, "_build_llm", lambda **kwargs: Model())
    state = M.AgentState(request="比较火星与金星", subtask_answers=["火星", "金星"])
    out = asyncio.run(M.compose_node(state))
    assert out["answer"] == "合并后的正文"
    assert out["session_title"] == "火星与金星"
    assert out["session_title_source"] == state.request


def test_title_rejects_invalid_provider_metadata():
    for value in (None, 12, "x" * 81, "  "):
        assert not session_title(AIMessage(content="", additional_kwargs={"session_title": value}))


def test_title_survives_checkpoint_and_is_not_requested_on_followup(monkeypatch):
    from langgraph.graph import START, END, StateGraph
    from langgraph.checkpoint.memory import InMemorySaver

    flags = []

    class Worker:
        async def ainvoke(self, state, **kwargs):
            flags.append(state["generate_title"])
            return {"messages": [AIMessage(content="完整回答", additional_kwargs={
                "session_title": "木星的卫星"} if state["generate_title"] else {})]}

    class Team:
        async def ainvoke(self, state, config, context):
            answer = await M._run_expert("researcher", state["request"], ctx=context)
            return {"messages": [
                AIMessage(content="", tool_calls=[{"name": "transfer_to_researcher",
                          "args": {"task": state["request"]}, "id": "call"}]),
                ToolMessage(content=answer, tool_call_id="call", name="transfer_to_researcher")]}

    monkeypatch.setattr(M, "_TEAM_WORKERS", {"researcher": Worker()})
    monkeypatch.setattr(M, "_team_graph", Team())
    monkeypatch.setattr(M, "load_profiles", lambda *_: [])
    monkeypatch.setattr(M, "memory_generation", lambda: 0)
    graph = StateGraph(M.AgentState)
    graph.add_node("begin", M.begin_turn_node)
    graph.add_node("team", M.team_node)
    graph.add_node("compose", M.compose_node)
    graph.add_edge(START, "begin")
    graph.add_edge("begin", "team")
    graph.add_edge("team", "compose")
    graph.add_edge("compose", END)
    app = graph.compile(checkpointer=InMemorySaver())

    async def run():
        config = {"configurable": {"thread_id": "title-checkpoint"}}
        first = await app.ainvoke({"request": "介绍木星的卫星"}, config)
        second = await app.ainvoke({"request": "继续讲讲木卫二"}, config)
        return first, second

    first, second = asyncio.run(run())
    assert flags == [True, False]
    assert first["session_title"] == second["session_title"] == "木星的卫星"
    assert second["session_title_source"] == "介绍木星的卫星"
