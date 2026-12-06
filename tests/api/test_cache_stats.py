import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from starforge.api import app
from starforge.config import settings
from starforge.core import cache as C
from starforge.core.cache_metrics import snapshot
from starforge.core.errors import CheckpointUnavailable


def test_cache_stats_are_authenticated_and_not_cacheable(monkeypatch):
    monkeypatch.setattr(settings, "api_token", "token")
    monkeypatch.setattr(C, "_get_redis", lambda: None)
    client = TestClient(app)
    assert client.get("/api/cache/stats").status_code == 401
    response = client.get("/api/cache/stats", headers={"Authorization": "Bearer token"})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["redis"]["available"] is False
    assert "redis://" not in response.text


def test_metrics_separate_exact_semantic_miss_and_error(redis_cache, monkeypatch):
    r, _ = redis_cache
    from starforge.core import cache_metrics as metrics
    monkeypatch.setattr(metrics, "_counts", {})
    monkeypatch.setattr(metrics, "_times", {})
    from collections import Counter
    monkeypatch.setattr(metrics, "_bytes", Counter())
    C.qa_set("u", "原问题", "正文", deletion_revision=0)
    C.qa_get("u", "原问题", deletion_revision=0)
    C.qa_get("u", "改写问题", deletion_revision=0)
    C.qa_get("other", "原问题", deletion_revision=0)
    def fail(*args):
        raise RuntimeError("unavailable")
    monkeypatch.setattr(r, "hget", fail)
    C.qa_get("u", "原问题", deletion_revision=0)
    stats = snapshot()["operations"]["qa.get"]
    assert stats["counts"] == {"exact_hit": 1, "semantic_hit": 1, "miss": 1, "error": 1}
    assert stats["bytes"] > 0
    assert stats["latency_ms"]["p99"] >= stats["latency_ms"]["p50"]


def test_unavailable_checkpoint_returns_retryable_503(monkeypatch):
    from starforge.routers import ask as A
    async def fail(request):
        raise CheckpointUnavailable("private backend details")
    monkeypatch.setattr(A, "_get_multiagent", fail)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            normal = await c.post("/api/ask", json={"request": "你好", "thread_id": "x"})
            stream = await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "x"})
            assert normal.status_code == 503 and normal.headers["Retry-After"] == "5"
            assert "private" not in normal.text and "private" not in stream.text
            assert "error" in stream.text
    asyncio.run(run())


@pytest.mark.parametrize("error_name", ["ConnectionError", "TimeoutError"])
def test_checkpoint_sdk_wrapped_write_failure_is_retryable_and_sanitized(monkeypatch, error_name):
    from unittest.mock import AsyncMock
    import redis
    from redisvl.exceptions import RedisVLError
    from langgraph.checkpoint.base import empty_checkpoint
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver
    from starforge.routers import ask as A

    # 执行实际 saver.aput -> AsyncSearchIndex.load 包装链；仅最底层写入替为离线故障。
    cp = AsyncRedisSaver(redis_url="redis://localhost:1")
    cp.checkpoints_index._get_client = AsyncMock(return_value=object())
    monkeypatch.setattr(type(cp.checkpoints_index._storage), "awrite", AsyncMock(
        side_effect=getattr(redis, error_name)("private redis host and credentials")))

    async def write_checkpoint():
        await cp.aput({"configurable": {"thread_id": "offline", "checkpoint_ns": ""}},
                      empty_checkpoint(), {"source": "loop", "step": 0}, {})

    class Graph:
        async def ainvoke(self, *args, **kwargs):
            await write_checkpoint()

    async def get_graph(request):
        return Graph()

    async def stream(*args, **kwargs):
        yield {"delta": "已生成的内容"}
        await write_checkpoint()

    monkeypatch.setattr(A, "_get_multiagent", get_graph)
    monkeypatch.setattr(A, "stream_answer", stream)
    monkeypatch.setattr(A, "schedule_prune", lambda *_: None)
    monkeypatch.setattr(settings, "api_token", "")

    async def run():
        try:
            with pytest.raises(RedisVLError) as caught:
                await write_checkpoint()
            assert isinstance(caught.value.__cause__, getattr(redis, error_name))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
                normal = await c.post("/api/ask", json={"request": "你好", "thread_id": "offline"})
                streamed = await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "offline"})
                assert normal.status_code == 503 and normal.headers["Retry-After"] == "5"
                assert "会话存储暂不可用" in normal.text
                assert "已生成的内容" in streamed.text and "会话存储暂不可用" in streamed.text
                assert "private" not in normal.text + streamed.text
                assert "credentials" not in normal.text + streamed.text
        finally:
            await cp.__aexit__(None, None, None)

    asyncio.run(run())


def test_generic_handler_classifies_wrapped_storage_errors_only():
    from fastapi import FastAPI
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redisvl.exceptions import RedisVLError
    from starforge.core.exception_handlers import register_exception_handlers

    local = FastAPI()
    register_exception_handlers(local)

    @local.get("/failure/{kind}")
    def failure(kind: str):
        error = RedisConnectionError("private") if kind == "connection" else ValueError("invalid schema")
        raise RedisVLError("SDK wrapper") from error

    with TestClient(local, raise_server_exceptions=False) as c:
        assert c.get("/failure/connection").status_code == 503
        assert c.get("/failure/schema").status_code == 500
