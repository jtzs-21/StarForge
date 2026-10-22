"""端到端修复的离线回归契约。"""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Overwrite

import starforge.orchestration.multiagent as MA
import starforge.routers.ask as ASK
from starforge.api import app
from starforge.config import settings
from starforge.schemas.ask import AskRequest


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    import starforge.sources.memory as memory
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(settings, "api_token", "")
    monkeypatch.setattr(ASK, "schedule_prune", lambda _: None)
    monkeypatch.setattr(ASK, "_ask_gate", None)


def test_history_replaces_summary_and_conversation():
    request = AskRequest(request="改写问题", history=[{"role": "user", "content": "保留的问题"}])
    payload = ASK._input(request)
    assert payload["summary"] == ""
    assert isinstance(payload["conversation"], Overwrite)
    assert payload["conversation"].value == ["用户：保留的问题"]
    assert "conversation" not in ASK._input(AskRequest(request="普通提问"))


def test_same_thread_is_serial_and_locks_are_reclaimed():
    async def run():
        active = peak = 0
        async def job():
            nonlocal active, peak
            async with ASK._session_guard("same"):
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
                active -= 1
        await asyncio.gather(job(), job(), job())
        assert peak == 1
        assert "same" not in ASK._thread_locks
    asyncio.run(run())


@pytest.mark.parametrize("phase", ["queue", "initialization"])
def test_deadline_covers_pre_execution_wait(monkeypatch, phase):
    monkeypatch.setattr(settings, "answer_deadline_seconds", 0.02)
    async def graph():
        if phase == "initialization":
            await asyncio.sleep(1)
        return object()
    monkeypatch.setattr(ASK, "_get_multiagent", graph)
    async def run():
        if phase == "queue":
            ASK._ask_gate = asyncio.Semaphore(0)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/ask/stream", json={"request": "你好", "thread_id": "budget"})
        assert "回答超时" in response.text
        assert "budget" not in ASK._thread_locks
    asyncio.run(run())


def test_unsafe_gate_does_not_generate_refusal_twice(monkeypatch):
    class LLM:
        async def ainvoke(self, _):
            return AIMessage(content='{"unsafe":true,"reason":"拒绝"}')
    async def unexpected(_):
        raise AssertionError("判定阶段不应生成拒绝语")
    monkeypatch.setattr(MA, "_build_llm", lambda **kw: LLM())
    monkeypatch.setattr(MA, "refuse_node", unexpected)
    result = asyncio.run(MA._gate_verdict(MA.AgentState(request="测试")))
    assert result == {"next": "refuse", "safety_verdict": "unsafe"}


def test_optional_memory_failure_is_not_an_answer_failure(monkeypatch):
    def fail(_):
        raise RuntimeError("离线")
    async def gate(_):
        return {"safety_verdict": "safe"}
    async def probe(_):
        return {}
    monkeypatch.setattr(MA, "load_memory_node", fail)
    monkeypatch.setattr(MA, "_gate_verdict", gate)
    monkeypatch.setattr(MA, "_jev_probe", probe)
    result = asyncio.run(MA.safety_gate_node(MA.AgentState(request="你好")))
    assert result["safety_verdict"] == "safe"
    assert result["memory_high"] is False


def test_observer_and_data_keep_all_tools_on_memory_hit():
    tools = [SimpleNamespace(name="observe_sky"), SimpleNamespace(name="nasa_apod"),
             SimpleNamespace(name="search_web")]
    class Request:
        state = {"request": "今晚看木星", "memory_high": True}
        messages = []
        def __init__(self):
            self.tools = tools
        def override(self, **kw):
            return kw
    for prefix in (MA._prefix_observer, MA._prefix_data):
        assert MA._TeamContext(prefix)._rewrite(Request())["tools"] == tools


def test_single_handoff_preserves_original_request():
    assert MA._task_text({"request": "它呢", "task": "查询木星"}) == "它呢"


def test_handoff_falls_back_to_task_without_original_request():
    assert MA._task_text({"request": "", "task": "查询木星"}) == "查询木星"


def test_declared_parts_use_their_own_task():
    receipt = ToolMessage(content="已声明共 2 个部分", name="declare_parts", tool_call_id="plan")
    assert MA._task_text({"request": "研究和观测木星", "task": "观测木星",
                          "messages": [receipt]}) == "观测木星"


def test_single_handoff_stops_without_supervisor_closing_call():
    call = AIMessage(content="", tool_calls=[{"name": "transfer_to_researcher", "args": {"task": "木星"}, "id": "c"}])
    reply = ToolMessage(content="答案", tool_call_id="c")
    assert MA._PlanStop._decision({"messages": [call, reply]}) == {"jump_to": "end"}


def test_multiple_transfers_are_normalized_before_execution():
    message = AIMessage(id="response", content="", tool_calls=[
        {"name": "transfer_to_researcher", "args": {"task": "研究木星"}, "id": "a"},
        {"name": "transfer_to_observer", "args": {"task": "观测木星"}, "id": "b"},
    ])
    result = MA._NormalizeDispatch().after_model({"messages": [message]}, None)
    normalized = result["messages"][0]
    assert normalized.id == message.id
    assert len(normalized.tool_calls) == 1
    assert normalized.tool_calls[0]["name"] == "declare_parts"


def test_canonical_done_includes_non_model_sources():
    class Graph:
        async def astream(self, *args, **kwargs):
            yield (), "messages", (AIMessage(content="正文"), {"langgraph_node": "compose"})
        async def aget_state(self, _):
            return SimpleNamespace(values={"answer": "正文\n\n来源：https://example.com"})
    async def run():
        frames = [f async for f in MA.stream_answer("问题", "canonical", Graph())]
        assert frames[-1]["done"] is True
        assert frames[-1]["answer"] == "正文\n\n来源：https://example.com"
    asyncio.run(run())


def test_default_route_does_not_wait_for_review(monkeypatch):
    monkeypatch.setattr(settings, "online_review", False)
    for route in ("research", "teach", "person", "observe", "data", "chat"):
        assert MA.route_after_compose(MA.AgentState(next=route)) == "postprocess"
    assert MA.route_after_compose(MA.AgentState(next="refuse")) == "__end__"


def test_background_queue_is_bounded(monkeypatch):
    monkeypatch.setattr(settings, "background_queue_size", 1)
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    async def wait(_):
        await asyncio.sleep(1)
    monkeypatch.setattr(MA, "_postprocess", wait)
    async def run():
        monkeypatch.setattr(MA, "_postprocess_tasks", set())
        await MA.postprocess_node(MA.AgentState())
        await MA.postprocess_node(MA.AgentState())
        assert len(MA._postprocess_tasks) == 1
        await MA.close_background_tasks()
    asyncio.run(run())


def test_public_page_does_not_expose_api_token(monkeypatch, tmp_path):
    import starforge.api as api
    monkeypatch.setattr(api, "WEB_DIST", tmp_path)
    monkeypatch.setattr(settings, "api_token", "private-test-token")
    (tmp_path / "index.html").write_text('<meta content="__API_TOKEN__">', encoding="utf-8")
    assert b"private-test-token" not in api.index().body
