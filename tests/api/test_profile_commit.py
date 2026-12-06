"""Exercise the real graph and HTTP/SSE commit boundary with an isolated database."""

import asyncio
import json
import os
import subprocess
import sys
import uuid
from contextlib import AsyncExitStack

import httpx
import pytest
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from starforge.core.coordination import close_coordination
from starforge.core.errors import CheckpointOutcomeUnknown
from starforge.core.exception_handlers import register_exception_handlers
from starforge.core.executor import BoundedExecutor
from starforge.core.redis_runtime import connection_args
from starforge.orchestration import checkpoint
from starforge.orchestration import multiagent as MA
from starforge.routers.ask import router
from starforge.sources import memory as M


@pytest.fixture
def sqlite_writer(monkeypatch, tmp_path):
    path = tmp_path / "memory.db"
    monkeypatch.setattr(M, "DB_PATH", path)
    M.save_profile("interest", "other user", user_id="other")
    process = subprocess.Popen(
        [sys.executable, "-c", """
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as conn:
    conn.execute('BEGIN IMMEDIATE')
    print('locked', flush=True)
    sys.stdin.readline()
""", str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )

    def release():
        if not process.stdin.closed:
            process.stdin.close()
        assert process.wait(timeout=5) == 0

    try:
        assert process.stdout.readline().strip() == "locked"
        yield release
    finally:
        release()
        process.stdout.close()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("outcome", ["committed", "canceled", "unknown"])
@pytest.mark.parametrize("native", [False, pytest.param(True, marks=pytest.mark.skipif(
    not os.getenv("STARFORGE_TEST_REDIS_URL"), reason="requires isolated Redis"))])
def test_profile_requires_confirmed_answer_with_sqlite_busy(monkeypatch, sqlite_writer, stream, outcome, native):
    class Saver(InMemorySaver):
        async def aput(self, *args, **kwargs):
            if outcome == "unknown":
                raise CheckpointOutcomeUnknown("test")
            return await super().aput(*args, **kwargs)

    async def run(saver, thread_id, app):
        entered = asyncio.Event()
        executor = BoundedExecutor(1, pending=2, name="profile-test")
        monkeypatch.setattr(MA, "_profile_executor", executor)

        async def gate(state):
            return {"safety_verdict": "safe"}

        async def team(state, config=None):
            return {"next": "chat", "answer": "synthetic answer"}

        async def compose(state):
            return {"conversation": ["用户：test", "助手：synthetic answer"]}

        async def extract(state):
            return {"save_type": "skip", "profiles": [
                {"key": "interest", "value": "astronomy"},
                {"key": "setup", "value": "telescope"},
            ]}

        profile_updater = MA.profile_updater_node
        loop = asyncio.get_running_loop()

        def run_profile(state):
            loop.call_soon_threadsafe(entered.set)
            return profile_updater(state)

        async def profile_node(state):
            result = await asyncio.to_thread(run_profile, state)
            if outcome == "canceled":
                await asyncio.Event().wait()
            return result

        monkeypatch.setattr(MA, "_build_team_graph", lambda: None)
        monkeypatch.setattr(MA, "safety_gate_node", gate)
        monkeypatch.setattr(MA, "team_node", team)
        monkeypatch.setattr(MA, "compose_node", compose)
        monkeypatch.setattr(MA, "memory_postprocess_node", extract)
        monkeypatch.setattr(MA, "profile_updater_node", profile_node)
        monkeypatch.setattr(MA, "_async_checkpointer", saver)
        monkeypatch.setattr(MA.settings, "user_id", "isolated")
        monkeypatch.setattr(MA.settings, "answer_deadline_seconds", 1.0)
        monkeypatch.setattr(app.state, "ask_gate", None, raising=False)
        cfg = {"configurable": {"thread_id": thread_id}}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            request = asyncio.create_task(client.post(
                "/api/ask/stream" if stream else "/api/ask",
                json={"request": "test", "thread_id": thread_id},
            ))
            try:
                await asyncio.wait_for(entered.wait(), timeout=1)
                if outcome == "canceled":
                    request.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await request
                else:
                    response = await request
                    if stream:
                        payload = [json.loads(line[6:]) for line in response.text.splitlines()
                                   if line.startswith("data: ")][-1]
                        if outcome == "committed":
                            assert payload.get("done") is True, payload
                        else:
                            assert payload.get("outcome") == "unknown", payload
                    else:
                        assert response.status_code == (200 if outcome == "committed" else 503), response.text
                        if outcome == "unknown":
                            assert response.json()["detail"]["outcome"] == "unknown"
                assert (await saver.aget_tuple(cfg) is not None) == (outcome == "committed")
                assert M.load_profiles("isolated") == []
            finally:
                sqlite_writer()
                # The FIFO marker waits for all submitted background profile writes.
                await asyncio.wrap_future(executor.submit(lambda: None))
                executor.shutdown()
                await asyncio.get_running_loop().shutdown_default_executor()

        assert sorted((row["key"], row["value"]) for row in M.load_profiles("isolated")) == (
            [("interest", "astronomy"), ("setup", "telescope")] if outcome == "committed" else []
        )
        assert M.load_profiles("other") == [{"key": "interest", "value": "other user"}]

    async def test_turn():
        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(router)
        thread_id = "profile-test-" + uuid.uuid4().hex
        async with AsyncExitStack() as cleanup:
            saver = Saver()
            if native:
                redis_url = os.environ["STARFORGE_TEST_REDIS_URL"]
                monkeypatch.setattr(MA.settings, "redis_checkpoint_url", redis_url)
                saver = await cleanup.enter_async_context(AsyncRedisSaver(
                    redis_url=redis_url, connection_args=connection_args(checkpoint=True),
                ))
                cleanup.push_async_callback(close_coordination, app)
                cleanup.push_async_callback(saver.adelete_thread, thread_id)
                if outcome == "unknown":
                    async def unknown(*args):
                        raise CheckpointOutcomeUnknown("test")

                    monkeypatch.setattr(checkpoint, "publish_checkpoint", unknown)
                monkeypatch.setattr("starforge.routers.ask.schedule_prune", lambda *_: None)
            await run(saver, thread_id, app)

    asyncio.run(test_turn())
