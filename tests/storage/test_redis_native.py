"""显式启用：STARFORGE_TEST_REDIS_URL；仅使用随机命名空间并清理自己的键/索引。"""
import asyncio
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import pytest
import redis

from starforge.config import settings
from starforge.core import cache as C
from starforge.core.coordination import ask_slot, close_coordination
from starforge.core.redis_runtime import connection_args

pytestmark = pytest.mark.skipif(not os.getenv("STARFORGE_TEST_REDIS_URL"),
                                reason="requires explicit isolated-namespace Redis test opt-in")


@pytest.fixture
def native(monkeypatch):
    url = os.environ["STARFORGE_TEST_REDIS_URL"]
    namespace = "test:starforge:redis:" + uuid.uuid4().hex
    r = redis.Redis.from_url(url, decode_responses=True, **connection_args())
    r.ping()
    monkeypatch.setattr(settings, "redis_cache_url", url)
    monkeypatch.setattr(settings, "redis_checkpoint_url", url)
    monkeypatch.setattr(settings, "redis_cache_namespace", namespace)
    monkeypatch.setattr(settings, "cache_vector_dimensions", 3)
    monkeypatch.setattr(C, "_get_redis", lambda: r)
    monkeypatch.setattr(C, "_index_state", {"identity": None, "index": None, "retry_at": 0.0})
    monkeypatch.setattr(C, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(C, "_embed", lambda q: [1.0, 0.0, 0.0])
    page_url = f"https://example.invalid/{namespace}"
    try:
        yield r, namespace, page_url
    finally:
        # 只删除本测试的随机命名空间及其确定的页面键，不调用全库清理。
        keys = list(r.scan_iter(namespace + ":*", count=500))
        keys.append(C.PAGE_PREFIX + C._key_hash(page_url))
        if keys:
            r.unlink(*keys)
        index_name = "starforge_cache_" + C._key_hash(C._prefix())[:20]
        for name in r.execute_command("FT._LIST"):
            if name == index_name or name.startswith(namespace + ":"):
                r.execute_command("FT.DROPINDEX", name)
        r.close()


def test_native_single_document_search_invalidation_and_ttl(native, monkeypatch):
    r, _, _ = native
    idx = C._get_index()
    assert idx is not None
    C.qa_set("u", "原问题", "记忆正文", topics=["木星,大红斑"], deletion_revision=0)
    C.qa_set("other", "原问题", "其他用户正文", deletion_revision=0)
    C.semantic_set("搜索原问题", "搜索正文", 60, scope="u")
    assert C.qa_get("u", "改写问题", deletion_revision=0)["memory_text"] == "记忆正文"
    assert C.qa_get("missing", "改写问题", deletion_revision=0) is None
    assert C.semantic_get("改写搜索", scope="u") == "搜索正文"
    assert C.semantic_get("搜索原问题", scope="other") is None
    key = C._record_key("qa", "u", "原问题", deletion_revision=0)
    assert r.type(key) == "hash" and 0 < r.ttl(key) <= C.QA_TTL
    assert "body" not in [a.name for a in idx.schema.fields.values()]
    C.invalidate_qa_for_topic("木星,大红斑")
    assert not r.exists(key)
    assert C.qa_get("u", "改写问题", deletion_revision=0) is None
    semantic_key = C._record_key("semantic", "u", "搜索原问题")
    r.pexpire(semantic_key, 1)
    time.sleep(0.02)
    assert C.semantic_get("改写搜索", scope="u") is None
    assert C.qa_get("other", "原问题", deletion_revision=0)["memory_text"] == "其他用户正文"


def test_native_exact_only_rewrite_and_page_quality(native, monkeypatch):
    r, _, url = native
    C._get_index()
    C.qa_set("u", "问题", "旧正文", deletion_revision=0)

    def fail(_):
        raise RuntimeError("embedding unavailable")

    monkeypatch.setattr(C, "_embed", fail)
    C.qa_set("u", "问题", "新正文", deletion_revision=0)
    assert C.qa_get("u", "问题", deletion_revision=0)["memory_text"] == "新正文"
    assert r.hget(C._record_key("qa", "u", "问题", deletion_revision=0), "has_vector") == "0"
    assert not r.hexists(C._record_key("qa", "u", "问题", deletion_revision=0), "emb")
    assert C.qa_get("u", "改写问题", deletion_revision=0) is None
    C.page_set(url, "全文", "fetch")
    C.page_set(url, "节选", "search")
    assert C.page_get(url)["text"] == "全文"


def test_native_checkpoint_survives_close_and_reconnect(native, monkeypatch):
    _, namespace, _ = native
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver
    from langgraph.graph import StateGraph, START, END
    from typing import TypedDict
    from starforge.orchestration import multiagent as M

    class State(TypedDict):
        count: int

    def saver(**kwargs):
        return AsyncRedisSaver(**kwargs, checkpoint_prefix=namespace + ":cp",
                               checkpoint_write_prefix=namespace + ":write")

    monkeypatch.setattr(M, "AsyncRedisSaver", saver)
    monkeypatch.setattr(M, "_async_checkpointer", None)
    thread_id = namespace.replace(":", "_")
    config = {"configurable": {"thread_id": thread_id}}

    def graph(cp):
        builder = StateGraph(State)
        builder.add_node("step", lambda state: {"count": state.get("count", 0) + 1})
        builder.add_edge(START, "step")
        builder.add_edge("step", END)
        return builder.compile(checkpointer=cp)

    async def run():
        try:
            cp = await M._get_async_checkpointer()
            assert (await graph(cp).ainvoke({"count": 0}, config, durability=M.DURABILITY))["count"] == 1
            await M.close_checkpointer()
            next_cp = await M._get_async_checkpointer()
            assert next_cp is not cp
            assert (await graph(next_cp).ainvoke({}, config, durability=M.DURABILITY))["count"] == 2
            assert await M.thread_exists(thread_id)
        finally:
            if M._async_checkpointer is not None:
                await M._async_checkpointer.adelete_thread(thread_id)
                await M.close_checkpointer()

    asyncio.run(run())


def test_native_shared_capacity_and_cancelled_waiter(native, monkeypatch):
    r, namespace, _ = native
    monkeypatch.setattr(settings, "redis_coordination_enabled", True)
    monkeypatch.setattr(settings, "max_concurrent_asks", 1)

    async def run():
        apps = [SimpleNamespace(state=SimpleNamespace()) for _ in range(2)]
        active = peak = 0
        async def work(app):
            nonlocal active, peak
            async with ask_slot(app):
                active += 1
                peak = max(active, peak)
                await asyncio.sleep(0.05)
                active -= 1
        try:
            await asyncio.gather(*(work(app) for app in apps))
            assert peak == 1
            async with ask_slot(apps[0]):
                waiting = asyncio.create_task(work(apps[1]))
                await asyncio.sleep(0.03)
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
            assert r.zcard(namespace + ":lease:asks") == 0
        finally:
            for app in apps:
                await close_coordination(app)

    asyncio.run(run())


def test_native_clearing_content_keeps_live_search_and_ask_leases(native, monkeypatch):
    r, namespace, _ = native
    monkeypatch.setattr(settings, "redis_coordination_enabled", True)
    monkeypatch.setattr(settings, "max_concurrent_asks", 1)

    class IsolatedMaintenance:
        # clear_caches 也兼容旧全局前缀；本集成测试只允许访问自己的随机命名空间。
        def scan_iter(self, pattern, **kwargs):
            if not pattern.startswith(namespace + ":"):
                return iter(())
            return r.scan_iter(pattern, **kwargs)

        def unlink(self, *keys):
            assert all(key.startswith(namespace + ":") for key in keys)
            return r.unlink(*keys)

    C.qa_set("u", "问题", "正文", deletion_revision=0)
    C.semantic_set("问题", "搜索正文", 60)
    lease_key = namespace + ":lease:search:active"
    lock = r.lock(lease_key, timeout=10)
    assert lock.acquire(blocking=False)
    monkeypatch.setattr(C, "_get_redis", lambda: IsolatedMaintenance())

    async def run():
        apps = [SimpleNamespace(state=SimpleNamespace()) for _ in range(2)]
        try:
            async with ask_slot(apps[0]):
                assert C.clear_caches() == 2
                assert lock.owned() and r.pttl(lease_key) > 0
                assert r.zcard(namespace + ":lease:asks") == 1
                assert not r.lock(lease_key, timeout=10).acquire(blocking=False)
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0.15), ask_slot(apps[1]):
                        pytest.fail("cache clear removed the active shared-capacity lease")
        finally:
            for app in apps:
                await close_coordination(app)

    try:
        asyncio.run(run())
    finally:
        lock.release()


def test_native_cross_process_search_coalesces_and_renews_lease(native):
    r, namespace, page_url = native
    query = namespace + " search"
    # 子进程各自拥有本地锁与客户端；3 秒租约覆盖超过 3 秒的搜索须依赖续租。
    code = r'''
import os, time
from starforge.config import settings
from starforge.core import cache as c
from starforge.core.redis_runtime import get_cache_redis, close_cache
from starforge.tools import web_tools as w
from starforge.tools.search import SearchResult
settings.redis_coordination_enabled=True
settings.search_lease_seconds=3
settings.search_wait_seconds=15
c._embed=lambda q:[1.0,0.0,0.0]
r=get_cache_redis()
base=settings.redis_cache_namespace
class Provider:
    def __init__(self,*a,**kw): pass
    def search(self,query):
        r.incr(base+':search_calls')
        time.sleep(3.3)
        return [SearchResult(url=os.environ['TEST_PAGE_URL'],title='test',content='x'*300)]
w.FallbackProvider=Provider
r.incr(base+':ready')
deadline=time.monotonic()+20
while not r.exists(base+':start'):
    if time.monotonic()>deadline: raise RuntimeError('start timeout')
    time.sleep(0.02)
assert 'x'*100 in w.search_web.func(os.environ['TEST_QUERY'])
close_cache()
'''
    env = {**os.environ, "REDIS_CACHE_URL": os.environ["STARFORGE_TEST_REDIS_URL"],
           "REDIS_CHECKPOINT_URL": os.environ["STARFORGE_TEST_REDIS_URL"],
           "REDIS_CACHE_NAMESPACE": namespace, "CACHE_VECTOR_DIMENSIONS": "3",
           "TEST_PAGE_URL": page_url, "TEST_QUERY": query,
           "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"}
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(root / "src")
    children = [subprocess.Popen([sys.executable, "-c", code], cwd=root, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    try:
        deadline = time.monotonic() + 25
        while int(r.get(namespace + ":ready") or 0) < 2:
            assert all(child.poll() is None for child in children), "search child exited before readiness"
            assert time.monotonic() < deadline, "search children readiness timeout"
            time.sleep(0.03)
        r.set(namespace + ":start", "1", ex=30)
        for child in children:
            _, stderr = child.communicate(timeout=25)
            assert child.returncode == 0, stderr.decode("utf-8", errors="replace")[-2500:]
        assert int(r.get(namespace + ":search_calls")) == 1
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=5)
