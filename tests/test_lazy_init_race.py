"""懒加载单例的线程安全。

背景：LangGraph 的同步节点跑在工作线程（非主线程，已实测），后台记忆线程又是另一个线程。
无锁的 `if _x is None: _x = build()` 会让两个线程同时通过判断、各建一个实例：

- memory._get_memory：多实例会分裂写入/落盘路径（flush 用的可能不是刚写的那个实例）
- cache._get_redis：_r=False（降级）判断会被并发覆盖，重复握手
- cache._embed_client：重复建 OpenAI 客户端

触发场景很日常：进程启动后第一个请求还在后台存记忆（实测 ~25s），用户又问了下一个问题。
"""
import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# 构造耗时必须模拟真实情况：生产里 Memory.from_config 要建 Milvus 连接（秒级），
# Redis.from_url 要 TCP 握手。若假构造函数瞬间返回，GIL 会让
# `if _x is None: _x = build()` 表现得像原子操作，竞态窗口消失、测试假通过。
_SLOW = 0.15


def _hammer(fn, n=8):
    """让 n 个线程尽可能同时进入 fn，收集其返回值。"""
    barrier = threading.Barrier(n)

    def run(_):
        barrier.wait()          # 同时开跑，最大化竞态窗口
        return fn()

    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(run, range(n)))


def test_get_client_returns_single_instance(monkeypatch):
    """并发首次调用 store.get_client 必须只创建一个 Milvus 客户端。

    （原先测的是 memory._get_memory —— 那个 Mem0 单例已随 mem0 一起移除，
    等价物是 store.get_client，同样是双检锁的懒加载单例。）
    """
    import starforge.store as S

    created = []

    class FakeClient:
        def __init__(self, *a, **k):
            time.sleep(_SLOW)       # 模拟真实建连耗时，撑开竞态窗口
            created.append(id(self))

    monkeypatch.setattr(S, "_client", None)
    monkeypatch.setattr(S, "MilvusClient", FakeClient)

    got = _hammer(S.get_client)
    assert len(created) == 1, f"MilvusClient 被构造了 {len(created)} 次，期望 1 次"
    assert len({id(x) for x in got}) == 1, f"拿到了 {len({id(x) for x in got})} 个不同实例"


def test_get_redis_returns_single_instance(monkeypatch):
    import starforge.cache as C

    created = []

    class FakeRedis:
        def ping(self):
            time.sleep(_SLOW)
            return True

    def fake_from_url(*a, **k):
        created.append(1)
        return FakeRedis()

    monkeypatch.setattr(C, "_r", None)
    monkeypatch.setattr(C.redis.Redis, "from_url", staticmethod(fake_from_url))

    got = _hammer(C._get_redis)
    assert len(created) == 1, f"Redis.from_url 被调用了 {len(created)} 次，期望 1 次"
    assert len({id(x) for x in got}) == 1


def test_embed_client_created_once(monkeypatch):
    """并发首次调用 _embed 只应创建一个 OpenAI 客户端（调用本身被假客户端吸收）。

    **每个线程用不同文本**：`_embed_cached` 是 lru_cache，同文本会被合并成一次调用，
    那样只有一个线程会走到加锁路径，测试就测不到锁了（而且会假通过）。
    不同文本才让 8 个线程真正并发争锁。
    """
    import starforge.cache as C

    created = []

    class FakeResp:
        data = [type("D", (), {"embedding": [0.1, 0.2]})()]

    class FakeOpenAI:
        def __init__(self, **k):
            time.sleep(_SLOW)       # 模拟真实客户端构造耗时，撑开竞态窗口
            created.append(1)
            self.embeddings = type("E", (), {
                "create": staticmethod(lambda **kw: FakeResp()),
            })()

    C._embed_cached.cache_clear()   # lru_cache 跨测试存活，先清干净
    monkeypatch.setattr(C, "_embed_client", None)
    monkeypatch.setattr(C, "OpenAI", FakeOpenAI)

    seq = itertools.count()          # _hammer 只传 fn()，用闭包给每次调用一个不同文本
    got = _hammer(lambda: C._embed(f"测试文本{next(seq)}"), n=8)
    assert len(created) == 1, f"OpenAI 客户端被创建了 {len(created)} 次，期望 1 次"
    assert all(g == [0.1, 0.2] for g in got)
    C._embed_cached.cache_clear()
