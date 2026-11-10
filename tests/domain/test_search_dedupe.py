"""搜索的并发去重（离线：桩掉 provider 与缓存，不联网）。"""
import re
import threading
import time

import pytest
import starforge.tools.web_tools as W
from starforge.tools.search import SearchResult

@pytest.fixture
def counted(monkeypatch):
    """桩掉缓存与 provider，记录真实搜索次数。"""
    calls: list[str] = []
    store: dict[str, str] = {}
    lock = threading.Lock()

    class FakeProvider:
        def __init__(self, *a, **kw):
            pass

        def search(self, query, max_results=5):
            with lock:
                calls.append(query)
            time.sleep(0.15)   # 模拟网络耗时，让并发窗口真实存在
            return [SearchResult(url="https://a.example", title="标题", content="摘要")]

    monkeypatch.setattr(W, "FallbackProvider", FakeProvider)
    monkeypatch.setattr(W, "semantic_get", lambda q: store.get(q))
    monkeypatch.setattr(W, "semantic_set", lambda q, t, ttl: store.__setitem__(q, t))
    W._query_locks.clear()
    return calls

def _run_concurrently(fn, n):
    """n 个线程同时调用 fn，返回各自结果。"""
    out, errors = [None] * n, []
    start = threading.Barrier(n)

    def worker(i):
        try:
            start.wait(timeout=5)   # 尽量同时起跑，制造真实并发
            out[i] = fn()
        except Exception as exc:   # pragma: no cover
            errors.append(exc)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    assert not errors, errors
    return out

def test_same_query_in_one_batch_searches_once(counted):
    """一批里连发的相同 query，只真正搜一次。"""
    outs = _run_concurrently(lambda: W.search_web.invoke({"query": "木星大红斑 观测"}), 4)
    assert len(counted) == 1, f"同一 query 实际搜了 {len(counted)} 次: {counted}"
    # 归一化出口包裹的随机 nonce 再比：nonce 每次都不同（防页面伪造闭合标签），
    # 这条断言比的是"四次拿到同一次搜索的内容"，不是包裹的随机部分。
    strip = lambda s: re.sub(r'id="[0-9a-f]{8}"', 'id="X"', s)
    assert all(strip(o) == strip(outs[0]) for o in outs), "并发返回的内容不一致"
    assert "https://a.example" in outs[0]


def test_cached_search_skips_distributed_lease(counted, monkeypatch):
    W.search_web.func("已经搜过的问题")
    def unexpected(*args):
        pytest.fail("cached search attempted a distributed lease")
    monkeypatch.setattr(W, "search_singleflight", unexpected)
    assert "https://a.example" in W.search_web.func("已经搜过的问题")
    assert len(counted) == 1

def test_different_queries_still_run_in_parallel(counted):
    """不同 query 不受锁影响（锁按 query 分，不是全局串行）——否则会把并行的好处抹掉。"""
    queries = [f"木星大红斑 {i}" for i in range(4)]
    t0 = time.time()
    out, errors = [None] * 4, []
    start = threading.Barrier(4)

    def worker(i):
        try:
            start.wait(timeout=5)
            t = time.time()
            out[i] = W.search_web.invoke({"query": queries[i]})
            out[i] = (out[i], time.time() - t)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    assert not errors, errors
    assert len(counted) == 4, f"不同 query 应各自搜一次，实际 {counted}"
    # 若被全局串行化，总耗时会接近 4×0.15；并行应明显更短
    assert time.time() - t0 < 0.5, "不同 query 被串行化了（锁的粒度太粗）"

def test_second_call_hits_cache_not_provider(counted):
    """串行调用第二次走缓存（原有语义缓存行为不能被锁破坏）。"""
    W.search_web.invoke({"query": "土星环"})
    W.search_web.invoke({"query": "土星环"})
    assert len(counted) == 1, f"第二次没走缓存: {counted}"

def test_lock_dict_is_bounded(counted):
    """锁表要有上限 —— 它是长驻进程里的模块级字典。"""
    n = W._MAX_QUERY_LOCKS + 40
    for i in range(n):
        W._query_lock(f"query-{i}")
    assert len(W._query_locks) <= W._MAX_QUERY_LOCKS, \
        f"锁表无上限增长: {len(W._query_locks)}"

def test_failure_is_not_cached_so_retry_can_succeed(counted, monkeypatch):
    """搜索失败不写缓存 —— 否则一次失败会让同一 query 在 1 小时内一直"失败"。"""
    class Boom:
        def __init__(self, *a, **kw):
            pass

        def search(self, *a, **kw):
            raise RuntimeError("限流")

    monkeypatch.setattr(W, "FallbackProvider", Boom)
    out = W.search_web.invoke({"query": "失败的查询"})
    from starforge.tools.contract import is_failure
    assert is_failure(out)
    # 不写缓存：第二次仍会真的去搜（此时换回可用的 provider）
    calls2: list[str] = []

    class Ok:
        def __init__(self, *a, **kw):
            pass

        def search(self, q, max_results=5):
            calls2.append(q)
            return [SearchResult(url="https://b.example", title="t", content="c")]

    monkeypatch.setattr(W, "FallbackProvider", Ok)
    out2 = W.search_web.invoke({"query": "失败的查询"})
    assert calls2 == ["失败的查询"], "失败被缓存了，重试无法成功"
    assert not is_failure(out2)
