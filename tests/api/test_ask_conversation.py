import asyncio
import json
import os
import uuid
from functools import partial

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from starforge.api import app
from starforge.config import settings
from starforge.core.coordination import close_coordination
from starforge.core.exception_handlers import register_exception_handlers
from starforge.core.redis_runtime import connection_args
from starforge.orchestration import multiagent as M
from starforge.routers.ask import router


def _client(application=app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test")


def _frames(response):
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ")]


def _config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


@pytest.fixture
def conversation_app(monkeypatch):
    async def setup(*, saver=None, wait=None, stream_text=False):
        if saver is None:
            saver = InMemorySaver()

        async def compose(state):
            get_stream_writer()({"progress": "tool_start", "name": "get_date_info"})
            if stream_text:
                await FakeListChatModel(responses=["已经流出的正文"]).ainvoke(state.request)
            if wait is not None:
                await wait(state)
            return {
                "answer": json.dumps({
                    "history": state.conversation, "summary": state.summary,
                    "previous_answer": state.answer, "title": state.session_title,
                }, ensure_ascii=False),
                "next": "chat",
                "conversation": ["用户：" + state.request, "助手：答复 " + state.request],
                **({"summary": "旧摘要", "session_title": "旧标题",
                    "session_title_source": "原问题", "memory_hits": 4}
                   if state.request == "原问题" else {}),
            }

        builder = StateGraph(M.AgentState)
        builder.add_node("begin_turn", M.begin_turn_node)
        builder.add_node("compose", compose)
        builder.add_edge(START, "begin_turn")
        builder.add_edge("begin_turn", "compose")
        builder.add_edge("compose", END)
        monkeypatch.setattr(M, "_build_graph", lambda: builder)
        monkeypatch.setattr(M, "_async_checkpointer", saver)
        monkeypatch.setattr(M, "memory_generation", lambda: 0)
        monkeypatch.setattr(app.state, "ask_gate", None, raising=False)
        return await M.build_multiagent()

    return setup


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("history", [
    [],
    [{"role": "user", "content": "保留的问题"}, {"role": "assistant", "content": "保留的回答"}],
    None,
])
def test_ask_history_reaches_graph(conversation_app, stream, history):
    async def run():
        await conversation_app()
        async with _client() as client:
            seed = await client.post("/api/ask", json={"request": "原问题"})
            assert seed.status_code == 200, seed.text
            payload = {"request": "新问题"}
            if history is not None:
                payload["history"] = history
            response = await client.post("/api/ask/stream" if stream else "/api/ask", json=payload)
            frame = _frames(response)[-1] if stream else response.json()
            assert response.status_code == 200, response.text
            return frame

    frame = asyncio.run(run())
    expected = {
        "history": ["用户：原问题", "助手：答复 原问题"] if history is None
        else ["用户：保留的问题", "助手：保留的回答"] if history else [],
        "summary": "旧摘要" if history is None else "",
        "previous_answer": "",
        "title": "旧标题" if history is None else "",
    }
    assert json.loads(frame["answer"]) == expected
    if stream:
        assert frame["done"] is True
        assert frame.get("title") == ("旧标题" if history is None else None)
    else:
        assert frame["memory_hits"] == 0


@pytest.mark.parametrize("history", [
    [{"role": "system", "content": "bad role"}],
    [{"role": "user", "content": 45}],
    [{"role": "user", "content": "x" * 32001}],
    [{"role": "assistant", "content": "x" * 32000}] * 5,
    [{"role": "user", "content": "x"}] * 201,
])
def test_invalid_history_is_rejected_at_the_http_boundary(conversation_app, history):
    async def run():
        await conversation_app()
        async with _client() as client:
            return await client.post("/api/ask", json={"request": "月亮", "history": history})

    response = asyncio.run(run())
    assert response.status_code == 422, response.text


def test_turn_blocks_same_thread_stream_delete_and_prune_but_allows_another_thread(
    conversation_app,
):
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def wait(state):
            if state.request == "第一轮":
                entered.set()
                await release.wait()

        class PruningSaver(InMemorySaver):
            def __init__(self):
                super().__init__()
                self.overlapping_prune = False

            async def aprune(self, thread_ids, **kwargs):
                self.overlapping_prune |= (
                    thread_ids == ["web"] and entered.is_set() and not release.is_set()
                )

        saver = PruningSaver()
        await conversation_app(saver=saver, wait=wait)
        async with _client() as client:
            async with asyncio.TaskGroup() as tasks:
                first = tasks.create_task(client.post("/api/ask", json={"request": "第一轮"}))
                try:
                    async with asyncio.timeout(5):
                        await entered.wait()
                        M.schedule_prune("web", app)
                        await asyncio.gather(*M._prune_tasks)
                        same = await client.post("/api/ask/stream", json={"request": "不要并行"})
                        deletion = await client.delete("/api/ask/threads/web")
                        other = await client.post("/api/ask", json={"request": "其他会话", "thread_id": "other"})
                finally:
                    release.set()
            assert first.result().status_code == other.status_code == 200
            assert _frames(same)[-1].get("error")
            assert deletion.status_code == 409
            assert not saver.overlapping_prune
            await asyncio.gather(*M._prune_tasks)
            deletion = await client.delete("/api/ask/threads/web")
            assert deletion.json()["ok"] is True
            assert await saver.aget_tuple(_config("web")) is None

    asyncio.run(run())


def test_sse_reads_the_saved_checkpoint_for_this_run(conversation_app):
    class LatestPointerChanged(InMemorySaver):
        async def aget_tuple(self, config):
            saved = await super().aget_tuple(config)
            if saved is not None and not config["configurable"].get("checkpoint_id"):
                saved.checkpoint["channel_values"].update(request_id="other", answer="其他轮正文")
            return saved

    async def run():
        await conversation_app(saver=LatestPointerChanged())
        async with _client() as client:
            frames = _frames(await client.post("/api/ask/stream", json={"request": "当前轮"}))
            assert frames[-1]["done"] is True
            assert json.loads(frames[-1]["answer"])["previous_answer"] == ""

    asyncio.run(run())


@pytest.mark.parametrize("abort", ["timeout", "cancel", "error"])
def test_aborted_history_replacement_preserves_checkpoint(conversation_app, monkeypatch, abort):
    async def run():
        entered = asyncio.Event()

        async def wait(state):
            if state.request != "中断轮":
                return
            entered.set()
            if abort == "error":
                raise RuntimeError("模拟模型错误")
            await asyncio.Future()

        await conversation_app(wait=wait)
        async with _client() as client:
            seed = await client.post("/api/ask", json={"request": "原问题"})
            assert seed.status_code == 200
            saver = M._async_checkpointer
            original = await saver.aget_tuple(_config("web"))
            if abort == "timeout":
                monkeypatch.setattr(settings, "answer_deadline_seconds", 0.1)
            task = asyncio.create_task(client.post("/api/ask/stream", json={
                "request": "中断轮", "history": [],
            }))
            async with asyncio.timeout(5):
                await entered.wait()
                if abort == "cancel":
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    assert _frames(await task)[-1].get("error")
                assert (await saver.aget_tuple(_config("web"))).config == original.config
                monkeypatch.setattr(settings, "answer_deadline_seconds", 30)
                retry = await client.post("/api/ask", json={"request": "重试"})
            assert retry.status_code == 200, retry.text
            seen = json.loads(retry.json()["answer"])
            assert seen["history"] == ["用户：原问题", "助手：答复 原问题"]
            assert seen["summary"] == "旧摘要"
            assert seen["title"] == "旧标题"

    asyncio.run(run())


@pytest.mark.parametrize("fault", ["write", "read", "foreign"])
def test_sse_finalization_failure_retains_streamed_text(conversation_app, fault):
    class FaultySaver(InMemorySaver):
        async def aput(self, config, checkpoint, metadata, new_versions):
            if fault == "write":
                raise RuntimeError("内部持久化写入故障")
            return await super().aput(config, checkpoint, metadata, new_versions)

        async def aget_tuple(self, config):
            saved = await super().aget_tuple(config)
            if saved is None:
                return None
            if fault == "read":
                raise RuntimeError("内部持久化读取故障")
            saved.checkpoint["channel_values"].update(request_id="another-run", answer="其他轮的正文")
            return saved

    async def run():
        await conversation_app(saver=FaultySaver(), stream_text=True)
        async with _client() as client:
            return _frames(await client.post("/api/ask/stream", json={"request": "当前轮"}))

    frames = asyncio.run(run())
    assert "已经流出的正文" in "".join(frame.get("delta", "") for frame in frames)
    assert not any(frame.get("done") or "answer" in frame for frame in frames)
    assert "请稍后重试" in frames[-1].get("error", "")


def test_sse_holds_lease_through_checkpoint_write_on_disconnect(conversation_app):
    async def run():
        writing = asyncio.Event()
        finish = asyncio.Event()

        class SlowSaver(InMemorySaver):
            async def aput(self, config, checkpoint, metadata, new_versions):
                writing.set()
                await finish.wait()
                return await super().aput(config, checkpoint, metadata, new_versions)

        saver = SlowSaver()
        await conversation_app(saver=saver, stream_text=True)
        async with _client() as client:
            turn = asyncio.create_task(client.post("/api/ask/stream", json={"request": "当前轮"}))
            async with asyncio.timeout(5):
                try:
                    await writing.wait()
                    assert not turn.done()
                    assert await saver.aget_tuple(_config("web")) is None
                    turn.cancel()
                    deletion = await client.delete("/api/ask/threads/web")
                    assert deletion.status_code == 409, deletion.text
                finally:
                    finish.set()
                with pytest.raises(asyncio.CancelledError):
                    await turn
            saved = await saver.aget_tuple(_config("web"))
            assert saved.checkpoint["channel_values"]["request"] == "当前轮"
            deletion = await client.delete("/api/ask/threads/web")
            assert deletion.json()["ok"] is True

    asyncio.run(run())


@pytest.mark.skipif(not os.getenv("STARFORGE_TEST_REDIS_URL"), reason="requires isolated Redis")
def test_native_workers_share_turn_lease_and_persist_sse_before_reconnect(
    conversation_app, monkeypatch,
):
    url = os.environ["STARFORGE_TEST_REDIS_URL"]
    scope = f"starforge:test:{uuid.uuid4().hex}"
    thread_id = f"{scope}-1"
    other_thread_id = f"{scope}-2"
    # The optional caching/capacity coordination setting stays disabled.
    # A Redis-backed conversation still requires a shared mutation lease.
    monkeypatch.setattr(settings, "redis_checkpoint_url", url)
    make_saver = partial(
        AsyncRedisSaver, redis_url=url, connection_args=connection_args(checkpoint=True),
        checkpoint_prefix=scope + ":checkpoint", checkpoint_write_prefix=scope + ":writes",
    )

    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()

        async def wait(state):
            if state.request == "原问题":
                entered.set()
                await release.wait()

        worker = FastAPI()
        register_exception_handlers(worker)
        worker.include_router(router)
        async with make_saver() as saver, make_saver() as other_saver:
            await conversation_app(saver=saver, wait=wait)
            # A second graph and connection pool model a distinct worker.
            async def build_other():
                return M._build_graph().compile(checkpointer=M.TurnCheckpointer(other_saver))
            worker.state.graph_task = asyncio.create_task(build_other())
            try:
                async with _client() as first, _client(worker) as second:
                    async with asyncio.TaskGroup() as tasks:
                        turn = tasks.create_task(first.post("/api/ask/stream", json={
                            "request": "原问题", "thread_id": thread_id,
                        }))
                        try:
                            async with asyncio.timeout(10):
                                await entered.wait()
                                same = await second.post("/api/ask", json={
                                    "request": "同会话", "thread_id": thread_id,
                                })
                                assert same.status_code == 409, same.text
                                deletion = await second.delete(f"/api/ask/threads/{thread_id}")
                                assert deletion.status_code == 409, deletion.text
                                other = await second.post("/api/ask", json={
                                    "request": "其他会话", "thread_id": other_thread_id,
                                })
                                assert other.status_code == 200, other.text
                        finally:
                            release.set()
                    final = _frames(turn.result())[-1]
                    assert final["done"] is True, final
                    await asyncio.gather(*M._prune_tasks)
                    reopened = await other_saver.aget_tuple(_config(thread_id))
                    assert reopened.checkpoint["channel_values"]["request_id"] == final["request_id"]
                    reply = await second.post("/api/ask", json={"request": "继续", "thread_id": thread_id})
                    assert json.loads(reply.json()["answer"])["history"] == [
                        "用户：原问题", "助手：答复 原问题",
                    ]
                    await asyncio.gather(*M._prune_tasks)
            finally:
                await saver.adelete_thread(thread_id)
                await saver.adelete_thread(other_thread_id)
                await close_coordination(app)
                await close_coordination(worker)
                for name in (saver.checkpoints_index.name, saver.checkpoint_writes_index.name):
                    await saver._redis.execute_command("FT.DROPINDEX", name)

    asyncio.run(run())
