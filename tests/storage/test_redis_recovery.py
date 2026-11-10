import asyncio
from types import SimpleNamespace

import pytest
import redis

from starforge.core import cache as C, redis_runtime as R
from starforge.core.errors import CheckpointUnavailable


def test_cache_connection_recovers_after_initial_failure(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(R.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(R, "_r", None)
    monkeypatch.setattr(R, "_retry_at", 0)
    clients = []

    class Client:
        def __init__(self):
            clients.append(self)
            self.closed = False

        def ping(self):
            if len(clients) == 1:
                raise redis.ConnectionError("temporary")

        def close(self):
            self.closed = True

    monkeypatch.setattr(R.redis.Redis, "from_url", lambda *a, **kw: Client())
    assert R.get_cache_redis() is None and clients[0].closed
    assert R.get_cache_redis() is None and len(clients) == 1
    now[0] += R.settings.redis_retry_cooldown + 1
    assert R.get_cache_redis() is clients[1]


def test_runtime_error_cools_down_and_reuses_reconnecting_pool(monkeypatch):
    now = [100.0]
    client = object()
    monkeypatch.setattr(R, "_r", client)
    monkeypatch.setattr(R, "_retry_at", 0)
    monkeypatch.setattr(R.time, "monotonic", lambda: now[0])
    R.cache_error(redis.ConnectionError("temporary"))
    assert R.get_cache_redis() is None
    now[0] += R.settings.redis_retry_cooldown + 1
    assert R.get_cache_redis() is client


def test_separate_coordination_outage_does_not_disable_healthy_cache(monkeypatch):
    monkeypatch.setattr(R.settings, "redis_cache_url", "redis://cache:6379")
    monkeypatch.setattr(R.settings, "redis_checkpoint_url", "redis://sessions:6379")
    monkeypatch.setattr(R, "_retry_at", 0.0)
    monkeypatch.setattr(R, "_coord_retry_at", 0.0)
    client = object()
    monkeypatch.setattr(R, "_r", client)
    R.coordination_error(redis.ConnectionError("sessions unavailable"))
    assert R.get_cache_redis() is client


def test_index_creation_recovers_after_cooldown(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(C.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(C, "_index_state", {"identity": None, "index": None, "retry_at": 0.0})
    monkeypatch.setattr(C, "_get_redis", lambda: object())
    attempts = []

    class Index:
        def __init__(self, *a, **kw):
            attempts.append(self)

        def create(self, **kw):
            if len(attempts) == 1:
                raise RuntimeError("temporary")

    monkeypatch.setattr("redisvl.index.SearchIndex", Index)
    assert C._get_index() is None
    assert C._get_index() is None and len(attempts) == 1
    now[0] += C.settings.redis_retry_cooldown + 1
    assert C._get_index() is attempts[1]


def test_checkpoint_initialization_is_single_and_retryable(monkeypatch):
    from starforge.orchestration import multiagent as M
    instances = []
    clock = [100.0]
    monkeypatch.setattr(M, "_async_checkpointer", None)
    monkeypatch.setattr(M, "_checkpoint_retry_at", 0.0)
    monkeypatch.setattr(M, "_checkpointer_lock", asyncio.Lock())
    monkeypatch.setattr(M.time, "monotonic", lambda: clock[0])

    class Saver:
        def __init__(self, **kw):
            instances.append(self)
            self.closed = False

        async def setup(self):
            await asyncio.sleep(0)
            if len(instances) == 1:
                raise redis.ConnectionError("temporary")

        async def __aexit__(self, *args):
            self.closed = True

    monkeypatch.setattr(M, "AsyncRedisSaver", Saver)

    async def run():
        with pytest.raises(CheckpointUnavailable):
            await M._get_async_checkpointer()
        assert M._async_checkpointer is None and instances[0].closed
        with pytest.raises(CheckpointUnavailable):
            await M._get_async_checkpointer()
        clock[0] += M.settings.redis_retry_cooldown + 1
        savers = await asyncio.gather(*(M._get_async_checkpointer() for _ in range(8)))
        assert len(instances) == 2 and all(s is instances[1] for s in savers)
        await M.close_checkpointer()
        assert instances[1].closed

    asyncio.run(run())


def test_failed_thread_lookup_does_not_claim_thread_exists(monkeypatch):
    from starforge.orchestration import multiagent as M

    class Saver:
        async def aget_tuple(self, *args):
            raise redis.ConnectionError("temporary")

    monkeypatch.setattr(M, "_async_checkpointer", Saver())
    with pytest.raises(CheckpointUnavailable):
        asyncio.run(M.thread_exists("thread"))


def test_failed_graph_task_is_replaced_after_storage_recovers(monkeypatch):
    from starforge.routers import ask as A
    attempts = []
    graph = object()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(graph_task=None)))

    async def build():
        attempts.append(True)
        if len(attempts) == 1:
            raise CheckpointUnavailable("temporary")
        await asyncio.sleep(0)
        return graph

    monkeypatch.setattr(A, "build_multiagent", build)

    async def run():
        with pytest.raises(CheckpointUnavailable):
            await A._get_multiagent(request)
        results = await asyncio.gather(*(A._get_multiagent(request) for _ in range(5)))
        assert len(attempts) == 2 and all(result is graph for result in results)

    asyncio.run(run())


def test_cancelling_one_waiter_does_not_cancel_shared_graph(monkeypatch):
    from starforge.routers import ask as A
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(graph_task=None)))
    graph = object()

    async def run():
        ready = asyncio.Event()
        async def build():
            await ready.wait()
            return graph
        monkeypatch.setattr(A, "build_multiagent", build)
        first = asyncio.create_task(A._get_multiagent(request))
        second = asyncio.create_task(A._get_multiagent(request))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        ready.set()
        assert await second is graph
        assert await A._get_multiagent(request) is graph

    asyncio.run(run())


def test_storage_error_classification_handles_implicit_context_and_cycles():
    from starforge.core.errors import is_storage_unavailable
    from redisvl.exceptions import RedisVLError

    try:
        try:
            raise redis.TimeoutError("private")
        except redis.TimeoutError:
            raise RedisVLError("implicit wrapper")
    except RedisVLError as wrapped:
        assert is_storage_unavailable(wrapped)
    error = RedisVLError("schema issue")
    error.__cause__ = error
    assert not is_storage_unavailable(error)
