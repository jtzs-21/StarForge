import asyncio
import json
import os
import uuid
from functools import partial

import httpx
import pytest
from anyio import BrokenResourceError
from fastapi import FastAPI
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from redis.exceptions import ConnectionError

from starforge.api import app
from starforge.config import settings
from starforge.core.coordination import close_coordination
from starforge.core.exception_handlers import register_exception_handlers
from starforge.core.redis_runtime import connection_args
from starforge.orchestration import multiagent as M
from starforge.orchestration import redis_checkpoint as R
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
    async def setup(*, saver=None, wait=None, stream_text=False, corrupt_request_id=False):
        if saver is None:
            saver = InMemorySaver()

        async def compose(state):
            get_stream_writer()({"progress": "tool_start", "name": "get_date_info"})
            if stream_text:
                await FakeListChatModel(responses=["已经流出的正文"]).ainvoke(state.request)
            if wait is not None:
                await wait(state)
            return {
                "answer": "完整答复。" * 1200 if state.request == "慢发送" else json.dumps({
                    "history": state.conversation, "summary": state.summary,
                    "previous_answer": state.answer, "title": state.session_title,
                }, ensure_ascii=False),
                "next": "chat",
                "conversation": ["用户：" + state.request, "助手：答复 " + state.request],
                **({"request_id": "another-run"} if corrupt_request_id else {}),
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


def test_question_and_history_accept_the_same_message_length(conversation_app):
    async def run():
        await conversation_app()
        async with _client() as client:
            content = "🌙" * 32000
            assert (await client.post("/api/ask", json={"request": content})).status_code == 200
            too_long = await client.post("/api/ask", json={"request": content + "🌙"})
            assert too_long.status_code == 422, too_long.text
            replay = await client.post("/api/ask", json={"request": "继续", "history": [
                {"role": "user", "content": content}, {"role": "assistant", "content": "答复"},
            ]})
            assert replay.status_code == 200, replay.text

    asyncio.run(run())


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


def test_sse_completion_does_not_depend_on_a_post_commit_read(conversation_app):
    class ReadLost(InMemorySaver):
        async def aget_tuple(self, config):
            if config["configurable"].get("checkpoint_id"):
                raise ConnectionError("synthetic exact state read outage")
            return await super().aget_tuple(config)

    async def run():
        await conversation_app(saver=ReadLost())
        async with _client() as client:
            frames = _frames(await client.post("/api/ask/stream", json={"request": "当前轮"}))
            assert frames[-1].get("done"), frames

    asyncio.run(run())


@pytest.mark.parametrize("endpoint", ["/api/ask", "/api/ask/stream"])
def test_confirmed_commit_may_finish_after_generation_deadline(conversation_app, monkeypatch, endpoint):
    class SlowSaver(InMemorySaver):
        async def aput(self, config, checkpoint, metadata, versions):
            await asyncio.sleep(0.3)
            return await super().aput(config, checkpoint, metadata, versions)

    async def run():
        monkeypatch.setattr(settings, "answer_deadline_seconds", 0.15)
        await conversation_app(saver=SlowSaver())
        async with _client() as client:
            reply = await client.post(endpoint, json={"request": "月亮"})
            assert reply.status_code == 200, reply.text
            if endpoint.endswith("stream"):
                assert _frames(reply)[-1].get("done"), reply.text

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


@pytest.mark.parametrize("fault", ["write", "foreign", "programming"])
def test_sse_finalization_failure_retains_streamed_text(conversation_app, fault):
    class FaultySaver(InMemorySaver):
        async def aput(self, config, checkpoint, metadata, new_versions):
            if fault == "write":
                raise ConnectionError("内部持久化写入故障")
            if fault == "programming":
                raise RuntimeError("内部持久化写入故障")
            return await super().aput(config, checkpoint, metadata, new_versions)

    async def run():
        await conversation_app(saver=FaultySaver(), stream_text=True, corrupt_request_id=fault == "foreign")
        async with _client() as client:
            return _frames(await client.post("/api/ask/stream", json={"request": "当前轮"}))

    frames = asyncio.run(run())
    assert "已经流出的正文" in "".join(frame.get("delta", "") for frame in frames)
    assert not any(frame.get("done") or "answer" in frame for frame in frames)
    assert "请稍后重试" in frames[-1].get("error", "")
    assert ("服务器内部错误" in frames[-1]["error"]) == (fault == "programming")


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


def test_shutdown_drains_a_dispatched_commit_before_closing_saver(conversation_app, monkeypatch):
    async def run():
        writing = asyncio.Event()
        resume = asyncio.Event()
        closed = asyncio.Event()

        class SlowSaver(InMemorySaver):
            async def aput(self, config, checkpoint, metadata, new_versions):
                writing.set()
                await resume.wait()
                assert not closed.is_set()
                return await super().aput(config, checkpoint, metadata, new_versions)

            async def __aexit__(self, *_):
                closed.set()

        await conversation_app(saver=SlowSaver())
        async with _client() as client:
            write = asyncio.create_task(client.post("/api/ask", json={"request": "进行中"}))
            async with asyncio.timeout(5):
                await writing.wait()
                monkeypatch.setattr(app.state, "checkpoint_closing", True, raising=False)
                shutdown = asyncio.create_task(M.close_checkpointer())
                try:
                    refused = await client.post("/api/ask", json={"request": "新会话", "thread_id": "other"})
                    assert refused.status_code == 503, refused.text
                    assert not closed.is_set()
                finally:
                    resume.set()
                assert (await write).status_code == 200
                await shutdown
                assert closed.is_set()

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


@pytest.fixture
def native_session(conversation_app, monkeypatch):
    url = os.getenv("STARFORGE_TEST_REDIS_URL")
    if not url:
        pytest.skip("requires isolated Redis")
    from starforge.routers import ask as routes

    monkeypatch.setattr(settings, "redis_checkpoint_url", url)
    monkeypatch.setattr(routes, "schedule_prune", lambda *_: None)
    thread_id = "test-head-" + uuid.uuid4().hex
    return conversation_app, AsyncRedisSaver(redis_url=url, connection_args=connection_args(checkpoint=True)), thread_id


@pytest.mark.parametrize("fault", ["preparation", "readback", "lost_ack", "unknown_ack", "deadline"])
def test_native_commit_result_matches_durable_head(native_session, monkeypatch, fault):
    setup, saver, thread_id = native_session

    async def run():
        async with saver:
            await setup(saver=saver, stream_text=True)
            legacy = M._build_graph().compile(checkpointer=saver)
            await legacy.ainvoke({"request": "原问题", "request_id": "legacy"}, _config(thread_id),
                                 durability=M.DURABILITY)
            seed = await saver.aget_tuple(_config(thread_id))
            aput, aget, evaluate = saver.aput.__func__, saver.aget_tuple, saver._redis.eval
            calls = 0

            async def prepared(self, *args, **kwargs):
                result = await aput(self, *args, **kwargs)
                raise ConnectionError("synthetic failure after SDK builds the candidate")

            async def read(config):
                if config["configurable"].get("checkpoint_id"):
                    raise ConnectionError("synthetic post-publication exact read loss")
                return await aget(config)

            async def eval_fault(script, nkeys, *args):
                nonlocal calls
                if script != R._PUBLISH:
                    return await evaluate(script, nkeys, *args)
                calls += 1
                if fault == "deadline":
                    await asyncio.sleep(0.35)
                result = await evaluate(script, nkeys, *args)
                if fault == "unknown_ack" or fault == "lost_ack" and calls == 1:
                    raise ConnectionError("synthetic acknowledgement loss after execution")
                return result

            if fault == "preparation":
                monkeypatch.setattr(type(saver), "aput", prepared)
            if fault == "readback":
                monkeypatch.setattr(saver, "aget_tuple", read)
            if fault == "deadline":
                monkeypatch.setattr(settings, "answer_deadline_seconds", 0.25)
            monkeypatch.setattr(saver._redis, "eval", eval_fault)
            try:
                async with _client() as client:
                    frame = _frames(await client.post("/api/ask/stream", json={
                        "request": "替换", "history": [], "thread_id": thread_id,
                    }))[-1]
                    after = await aget(_config(thread_id))
                    if fault == "preparation":
                        assert frame.get("error") and not frame.get("done"), frame
                        assert after.config == seed.config
                        monkeypatch.setattr(type(saver), "aput", aput)
                    elif fault == "unknown_ack":
                        assert frame.get("outcome") == "unknown", frame
                        assert not frame.get("done")
                        assert frame["request_id"] == after.checkpoint["channel_values"]["request_id"]
                    else:
                        assert frame.get("done"), frame
                        assert frame["request_id"] == after.checkpoint["channel_values"]["request_id"]
                        assert calls == (2 if fault == "lost_ack" else 1)
                    monkeypatch.setattr(saver._redis, "eval", evaluate)
                    monkeypatch.setattr(settings, "answer_deadline_seconds", 5)
                    retry = await client.post("/api/ask", json={"request": "继续", "thread_id": thread_id})
                    question = "原问题" if fault == "preparation" else "替换"
                    assert json.loads(retry.json()["answer"])["history"][0] == "用户：" + question
            finally:
                await saver.adelete_thread(thread_id)
                await close_coordination(app)

    asyncio.run(run())


@pytest.mark.parametrize("mutation", [
    "publish", "publish_after_delete", "publish_after_expiry", "publish_after_head_expiry", "delete", "prune",
])
def test_native_stale_mutation_cannot_overwrite_or_remove_a_new_commit(native_session, monkeypatch, mutation):
    setup, saver, thread_id = native_session

    async def run():
        async with saver:
            await setup(saver=saver)
            newer_app = FastAPI()
            register_exception_handlers(newer_app)
            newer_app.include_router(router)
            evaluate = saver._redis.eval
            entered = asyncio.Event()
            resume = asyncio.Event()
            script_under_test = {"delete": R._DELETE, "prune": R._PRUNE}.get(mutation, R._PUBLISH)

            async def delay(script, nkeys, *args):
                if script == script_under_test and not entered.is_set():
                    entered.set()
                    await resume.wait()
                return await evaluate(script, nkeys, *args)

            try:
                async with _client() as first, _client(newer_app) as newer:
                    if mutation != "publish_after_expiry":
                        for question in ("原问题", "第二轮", "第三轮"):
                            seed = await first.post("/api/ask", json={"request": question, "thread_id": thread_id})
                            assert seed.status_code == 200, seed.text
                    monkeypatch.setattr(saver._redis, "eval", delay)
                    if mutation.startswith("publish"):
                        stale = first.post("/api/ask", json={"request": "旧写入", "thread_id": thread_id, "history": []})
                    elif mutation == "delete":
                        stale = first.delete(f"/api/ask/threads/{thread_id}")
                    else:
                        stale = M._prune_bg(thread_id, app)
                    pending = asyncio.create_task(stale)
                    async with asyncio.timeout(8):
                        try:
                            await entered.wait()
                            if mutation == "publish_after_head_expiry":
                                assert await saver._redis.exists(R.thread_lease_key(thread_id))
                                key = R.latest_key(saver, thread_id)
                                previous = await saver.aget_tuple(_config(thread_id))
                                assert await saver._redis.pexpire(key, 20)
                                while await saver._redis.exists(key):
                                    await asyncio.sleep(0.01)
                            elif mutation != "prune":
                                assert await saver._redis.delete(R.thread_lease_key(thread_id)) == 1
                            if mutation == "publish_after_expiry":
                                turn = await newer.post("/api/ask", json={"request": "新提交", "thread_id": thread_id})
                                assert turn.status_code == 200, turn.text
                            if mutation in ("publish_after_delete", "publish_after_expiry"):
                                deleted = await newer.delete(f"/api/ask/threads/{thread_id}")
                                assert deleted.json().get("ok"), deleted.text
                                if mutation == "publish_after_expiry":
                                    key = R.latest_key(saver, thread_id)
                                    assert await saver._redis.pexpire(key, 20)
                                    while await saver._redis.exists(key):
                                        await asyncio.sleep(0.01)
                                    # The original head was also absent. The
                                    # old lease must still prevent publication.
                                    assert not await M.thread_exists(thread_id)
                            elif mutation != "publish_after_head_expiry":
                                turn = await newer.post("/api/ask", json={"request": "新提交", "thread_id": thread_id})
                                assert turn.status_code == 200, turn.text
                        finally:
                            resume.set()
                        result = await pending
                    if mutation != "prune":
                        assert result.status_code == 503, result.text
                    if mutation in ("publish_after_delete", "publish_after_expiry"):
                        assert not await M.thread_exists(thread_id)
                        fresh = await newer.post("/api/ask", json={"request": "重新开始", "thread_id": thread_id})
                        assert json.loads(fresh.json()["answer"])["history"] == []
                    elif mutation == "publish_after_head_expiry":
                        assert await R.read_head(saver, thread_id) == b""
                        saved = await saver.aget_tuple(previous.config)
                        assert saved.checkpoint["channel_values"]["request"] == "第三轮"
                    else:
                        state = (await saver.aget_tuple(_config(thread_id))).checkpoint["channel_values"]
                        assert state["request"] == "新提交"
                        assert state["conversation"][0] == "用户：原问题"
            finally:
                await saver.adelete_thread(thread_id)
                await saver._redis.delete(R.latest_key(saver, thread_id))
                await close_coordination(app)
                await close_coordination(newer_app)

    asyncio.run(run())


def test_native_disconnect_during_acknowledgement_leaves_a_single_committed_turn(native_session, monkeypatch):
    setup, saver, thread_id = native_session

    async def run():
        async with saver:
            await setup(saver=saver, stream_text=True)
            entered = asyncio.Event()
            resume = asyncio.Event()
            evaluate = saver._redis.eval

            async def delay_ack(script, nkeys, *args):
                result = await evaluate(script, nkeys, *args)
                if script == R._PUBLISH:
                    entered.set()
                    await resume.wait()
                return result

            monkeypatch.setattr(saver._redis, "eval", delay_ack)
            try:
                async with _client() as client:
                    turn = asyncio.create_task(client.post("/api/ask/stream", json={
                        "request": "已提交", "thread_id": thread_id,
                    }))
                    async with asyncio.timeout(5):
                        try:
                            await entered.wait()
                            turn.cancel()
                            blocked = await client.delete(f"/api/ask/threads/{thread_id}")
                            assert blocked.status_code == 409, blocked.text
                        finally:
                            resume.set()
                        with pytest.raises(asyncio.CancelledError):
                            await turn
                    retry = await client.post("/api/ask", json={"request": "继续", "thread_id": thread_id})
                    assert json.loads(retry.json()["answer"])["history"] == ["用户：已提交", "助手：答复 已提交"]
            finally:
                await saver.adelete_thread(thread_id)
                await close_coordination(app)

    asyncio.run(run())


def test_native_delete_reconciles_a_lost_acknowledgement(native_session, monkeypatch):
    setup, saver, thread_id = native_session

    async def run():
        async with saver:
            await setup(saver=saver)
            evaluate = saver._redis.eval
            calls = 0

            async def lose_ack(script, nkeys, *args):
                nonlocal calls
                result = await evaluate(script, nkeys, *args)
                if script == R._DELETE:
                    calls += 1
                    if calls == 1:
                        raise ConnectionError("synthetic deletion acknowledgement loss")
                return result

            try:
                async with _client() as client:
                    seed = await client.post("/api/ask", json={"request": "原问题", "thread_id": thread_id})
                    assert seed.status_code == 200
                    monkeypatch.setattr(saver._redis, "eval", lose_ack)
                    deleted = await client.delete(f"/api/ask/threads/{thread_id}")
                    assert deleted.json().get("ok"), deleted.text
                    assert calls == 2
                    assert not await M.thread_exists(thread_id)
            finally:
                await saver._redis.delete(R.latest_key(saver, thread_id))
                await saver.adelete_thread(thread_id)
                await close_coordination(app)

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_committed_sse_does_not_hold_capacity_while_asgi_send_is_blocked(native_session, monkeypatch, cancel):
    setup, saver, thread_id = native_session

    async def run():
        async with saver:
            await setup(saver=saver)
            monkeypatch.setattr(settings, "max_concurrent_asks", 1)
            monkeypatch.setattr(settings, "redis_coordination_enabled", True)
            monkeypatch.setattr(settings, "answer_deadline_seconds", 0.75)
            monkeypatch.setattr(settings, "redis_cache_namespace", thread_id)
            stalled = asyncio.Event()
            resume = asyncio.Event()
            sent = bytearray()
            request = json.dumps({"request": "慢发送", "thread_id": thread_id}).encode()
            path = "/api/ask/stream"
            scope = {
                "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3" if cancel else "2.4"},
                "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
                "raw_path": path.encode(), "query_string": b"", "root_path": "",
                "headers": [(b"content-type", b"application/json"), (b"host", b"test")],
                "client": ("127.0.0.1", 12345), "server": ("test", 80),
            }
            receive_queue = asyncio.Queue()
            receive_queue.put_nowait({"type": "http.request", "body": request, "more_body": False})

            async def send(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    stalled.set()
                    await resume.wait()
                    sent.extend(message["body"])

            loop = asyncio.get_running_loop()
            started = loop.time()
            stream = asyncio.create_task(app(scope, receive_queue.get, send))
            try:
                async with _client() as client, asyncio.timeout(6):
                    await stalled.wait()
                    while (saved := await saver.aget_tuple(_config(thread_id))) is None:
                        await asyncio.sleep(0.01)
                    committed_id = saved.checkpoint["channel_values"]["request_id"]
                    same = await client.post("/api/ask", json={"request": "同会话", "thread_id": thread_id})
                    other = await client.post("/api/ask", json={"request": "另一会话", "thread_id": thread_id + "-other"})
                    assert (same.status_code, other.status_code) == (200, 200), (same.text, other.text)
                    assert not stream.done()
                    assert not await saver._redis.exists(R.thread_lease_key(thread_id))
                    assert not await saver._redis.zcard(thread_id + ":lease:asks")
                    # Keep the transport paused beyond the generation deadline.
                    await asyncio.sleep(max(started + settings.answer_deadline_seconds + 0.05 - loop.time(), 0))
                    if cancel:
                        receive_queue.put_nowait({"type": "http.disconnect"})
                        try:
                            await stream
                        except* BrokenResourceError:
                            # FastAPI may close the keepalive receiver before
                            # its sender is cancelled when ASGI output stalls.
                            pass
                        assert not sent
                        retry = await client.post("/api/ask", json={"request": "断开后继续", "thread_id": thread_id})
                        assert json.loads(retry.json()["answer"])["history"][0] == "用户：慢发送"
                    else:
                        resume.set()
                        await stream
                        final = _frames(httpx.Response(200, content=bytes(sent)))[-1]
                        assert final["done"] and final["request_id"] == committed_id
                        assert "完整答复" in final["answer"]
            finally:
                resume.set()
                if not stream.done():
                    await asyncio.wait_for(stream, timeout=5)
                for cleanup in (thread_id, thread_id + "-other"):
                    await saver.adelete_thread(cleanup)
                await close_coordination(app)

    asyncio.run(run())


def test_native_delete_does_not_hide_a_truncated_cleanup_plan(native_session, monkeypatch):
    setup, saver, thread_id = native_session

    async def run():
        async with saver:
            await setup(saver=saver)
            search = saver.checkpoints_index.search

            async def truncated(query):
                result = await search(query)
                result.total = len(result.docs) + 1
                return result

            try:
                async with _client() as client:
                    seed = await client.post("/api/ask", json={"request": "保留内容", "thread_id": thread_id})
                    assert seed.status_code == 200, seed.text
                    prior = await R.read_head(saver, thread_id)
                    with monkeypatch.context() as patch:
                        patch.setattr(saver.checkpoints_index, "search", truncated)
                        deletion = await client.delete(f"/api/ask/threads/{thread_id}")
                    assert deletion.status_code == 503, deletion.text
                    assert await R.read_head(saver, thread_id) == prior
                    assert await M.thread_exists(thread_id)
            finally:
                await saver.adelete_thread(thread_id)
                await close_coordination(app)

    asyncio.run(run())


def test_native_delete_expires_receipt_and_does_not_make_one_for_nonexistent_threads(native_session):
    setup, saver, thread_id = native_session

    async def run():
        async with saver:
            await setup(saver=saver)
            key = R.latest_key(saver, thread_id)
            try:
                async with _client() as client, asyncio.timeout(5):
                    for _ in range(2):
                        assert (await client.delete(f"/api/ask/threads/{thread_id}")).json().get("ok")
                        assert await saver._redis.ttl(key) == -2
                    seed = await client.post("/api/ask", json={"request": "待删除", "thread_id": thread_id})
                    assert seed.status_code == 200
                    assert (await client.delete(f"/api/ask/threads/{thread_id}")).json().get("ok")
                    assert 0 < await saver._redis.pttl(key) <= 60_000
                    receipt = await R.read_head(saver, thread_id)
                    assert R.is_deleted_head(receipt)
                    await saver._redis.pexpire(key, 100)
                    assert (await client.delete(f"/api/ask/threads/{thread_id}")).json().get("ok")
                    assert await saver._redis.pttl(key) <= 100
                    while await saver._redis.exists(key):
                        await asyncio.sleep(0.01)
                    assert not await M.thread_exists(thread_id)
                    assert (await client.delete(f"/api/ask/threads/{thread_id}")).json().get("ok")
                    assert not await saver._redis.exists(key)
                    fresh = await client.post("/api/ask", json={"request": "重新开始", "thread_id": thread_id})
                    assert json.loads(fresh.json()["answer"])["history"] == []
            finally:
                await saver.adelete_thread(thread_id)
                await saver._redis.delete(key)
                await close_coordination(app)

    asyncio.run(run())


def test_disconnect_during_committed_sse_release_cleans_the_native_capacity_lease(native_session, monkeypatch):
    setup, saver, thread_id = native_session

    async def run():
        from starforge.core import coordination

        async with saver:
            await setup(saver=saver)
            monkeypatch.setattr(settings, "redis_coordination_enabled", True)
            monkeypatch.setattr(settings, "max_concurrent_asks", 1)
            monkeypatch.setattr(settings, "redis_cache_namespace", thread_id)
            redis = coordination._async_coordination_client(app)
            releasing = asyncio.Event()
            resume = asyncio.Event()
            zrem = redis.zrem

            async def delay_zrem(*args):
                releasing.set()
                await resume.wait()
                return await zrem(*args)

            monkeypatch.setattr(redis, "zrem", delay_zrem)
            try:
                async with _client() as client, asyncio.timeout(6):
                    stream = asyncio.create_task(client.post("/api/ask/stream", json={
                        "request": "先保存", "thread_id": thread_id,
                    }))
                    try:
                        await releasing.wait()
                        assert await M.thread_exists(thread_id)
                        stream.cancel()
                        await asyncio.sleep(0)
                    finally:
                        resume.set()
                    with pytest.raises(asyncio.CancelledError):
                        await stream
                    assert not await redis.zcard(thread_id + ":lease:asks")
                    assert not await redis.exists(R.thread_lease_key(thread_id))
                    reply = await client.post("/api/ask", json={"request": "继续", "thread_id": thread_id})
                    assert json.loads(reply.json()["answer"])["history"][0] == "用户：先保存"
            finally:
                await close_coordination(app)
                await saver.adelete_thread(thread_id)

    asyncio.run(run())
