import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from redis.exceptions import ConnectionError

from starforge.config import settings
from starforge.core.exception_handlers import register_exception_handlers
from starforge.orchestration import multiagent as M
from starforge.routers import ask as routes
from starforge.schemas.ask import AskRequest


HTTP = "/api/ask"
SSE = "/api/ask/stream"
TIMEOUT = "回答超时，已中止本轮"
UNAVAILABLE = "会话存储暂不可用，请稍后重试"


@pytest.fixture
def cold_app(monkeypatch):
    application = FastAPI()
    application.include_router(routes.router)
    register_exception_handlers(application)
    cold = SimpleNamespace(attempts=[], invoked=[], fail=False)

    async def answer(state):
        cold.invoked.append(state.thread_id)
        return {"answer": "合成回答", "next": "chat"}

    class Saver(InMemorySaver):
        def __init__(self, **_):
            super().__init__()
            cold.attempts.append(self)
            self.closed = False

        async def setup(self):
            cold.started.set()
            await cold.release.wait()
            if cold.fail:
                raise ConnectionError("合成的初始化故障")

        async def __aexit__(self, *_):
            self.closed = True

    graph = StateGraph(M.AgentState)
    graph.add_node("begin_turn", M.begin_turn_node)
    graph.add_node("answer", answer)
    graph.add_edge(START, "begin_turn")
    graph.add_edge("begin_turn", "answer")
    graph.add_edge("answer", END)
    monkeypatch.setattr(M, "_build_graph", lambda: graph)
    monkeypatch.setattr(M, "memory_generation", lambda: 0)
    monkeypatch.setattr(M, "_async_checkpointer", None)
    monkeypatch.setattr(M, "AsyncRedisSaver", Saver)
    monkeypatch.setattr(settings, "redis_retry_cooldown", 0)
    monkeypatch.setattr(settings, "max_concurrent_asks", 2)
    monkeypatch.setattr(settings, "api_token", "")
    return application, cold


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _post(client, endpoint, thread):
    return client.post(endpoint, json={"request": "合成问题", "thread_id": thread})


def _frames(response):
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def _assert_error(response, endpoint, status, message):
    if endpoint == SSE:
        assert _frames(response) == [{"error": message, "outcome": "uncommitted"}]
    else:
        assert response.status_code == status
        assert response.json()["message"] == message


def _assert_answer(response, endpoint):
    if endpoint == SSE:
        final = _frames(response)[-1]
        assert final.get("done") and final.get("answer") == "合成回答", final
    else:
        assert response.status_code == 200, response.text
        assert response.json()["answer"] == "合成回答"


@pytest.mark.parametrize("endpoint", [HTTP, SSE])
def test_cold_wait_spends_answer_budget_without_cancelling_another_waiter(cold_app, monkeypatch, endpoint):
    app, cold = cold_app
    other_endpoint = HTTP if endpoint == SSE else SSE

    async def run():
        cold.started = asyncio.Event()
        cold.release = asyncio.Event()
        second_waiting = asyncio.Event()
        get_graph = routes._get_multiagent

        async def observe_graph_wait(request):
            if request.url.path == other_endpoint:
                second_waiting.set()
            return await get_graph(request)

        monkeypatch.setattr(routes, "_get_multiagent", observe_graph_wait)
        async with _client(app) as client, asyncio.timeout(4):
            monkeypatch.setattr(settings, "answer_deadline_seconds", 0.15)
            first = asyncio.create_task(_post(client, endpoint, "expires"))
            await cold.started.wait()
            shared = app.state.graph_task
            monkeypatch.setattr(settings, "answer_deadline_seconds", 3)
            second = asyncio.create_task(_post(client, other_endpoint, "survives"))
            await second_waiting.wait()

            _assert_error(await first, endpoint, 504, TIMEOUT)
            assert app.state.graph_task is shared and not shared.done()
            assert not second.done() and not cold.invoked

            cold.release.set()
            _assert_answer(await second, other_endpoint)
            _assert_answer(await _post(client, endpoint, "follow-up"), endpoint)
            assert len(cold.attempts) == 1
            assert cold.invoked == ["survives", "follow-up"]

    asyncio.run(run())


@pytest.mark.parametrize("endpoint", [HTTP, SSE])
def test_follow_up_retries_cold_setup_that_failed_after_last_waiter_timed_out(cold_app, monkeypatch, endpoint):
    app, cold = cold_app

    async def run():
        cold.started = asyncio.Event()
        cold.release = asyncio.Event()
        failed = asyncio.Event()
        cold.fail = True
        async with _client(app) as client, asyncio.timeout(4):
            monkeypatch.setattr(settings, "answer_deadline_seconds", 0.15)
            first = asyncio.create_task(_post(client, endpoint, "expires"))
            await cold.started.wait()
            app.state.graph_task.add_done_callback(lambda _: failed.set())
            _assert_error(await first, endpoint, 504, TIMEOUT)

            cold.release.set()
            await failed.wait()
            assert cold.attempts[0].closed
            cold.fail = False
            monkeypatch.setattr(settings, "answer_deadline_seconds", 3)
            _assert_answer(await _post(client, endpoint, "retry"), endpoint)
            assert len(cold.attempts) == 2 and cold.invoked == ["retry"]

    asyncio.run(run())


@pytest.mark.parametrize("endpoint", [HTTP, SSE])
def test_shutdown_cancellation_settles_cold_waiters_without_restarting_graph(cold_app, endpoint):
    app, cold = cold_app

    async def run():
        cold.started = asyncio.Event()
        cold.release = asyncio.Event()
        async with _client(app) as client, asyncio.timeout(4):
            waiting = asyncio.create_task(_post(client, endpoint, "waiting"))
            await cold.started.wait()
            app.state.checkpoint_closing = True
            app.state.graph_task.cancel()

            _assert_error(await waiting, endpoint, 503, UNAVAILABLE)
            _assert_error(await _post(client, endpoint, "after-shutdown"), endpoint, 503, UNAVAILABLE)
            assert len(cold.attempts) == 1 and cold.attempts[0].closed
            assert not cold.invoked

    asyncio.run(run())


def test_committed_stream_releases_capacity_before_delivering_the_answer(cold_app, monkeypatch):
    app, cold = cold_app
    monkeypatch.setattr(settings, "max_concurrent_asks", 1)

    async def run():
        cold.started = asyncio.Event()
        cold.release = asyncio.Event()
        cold.release.set()
        sending = asyncio.Event()
        resume = asyncio.Event()

        class PausedOutput(asyncio.Queue):
            async def put(self, frame):
                if frame.get("delta"):
                    sending.set()
                    await resume.wait()
                await super().put(frame)

        async def connected():
            return False

        request = SimpleNamespace(app=app, is_disconnected=connected)
        queue = PausedOutput()
        producer = asyncio.create_task(routes._produce_events(
            AskRequest(request="合成问题", thread_id="paused"), request, queue,
        ))
        try:
            async with _client(app) as client, asyncio.timeout(4):
                await sending.wait()
                saved = await cold.attempts[0].aget_tuple({"configurable": {"thread_id": "paused"}})
                committed_id = saved.checkpoint["channel_values"]["request_id"]
                _assert_answer(await _post(client, HTTP, "paused"), HTTP)
                _assert_answer(await _post(client, HTTP, "independent"), HTTP)
                assert not producer.done()

                resume.set()
                await producer
                frames = [queue.get_nowait() for _ in range(queue.qsize())]
                assert "".join(frame.get("delta", "") for frame in frames) == "合成回答"
                assert frames[-1] == {
                    "done": True, "answer": "合成回答", "request_id": committed_id,
                }
        finally:
            if not producer.done():
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)

    asyncio.run(run())
