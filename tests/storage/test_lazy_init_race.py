"""懒加载单例的线程安全。"""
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
    """并发首次调用 store.get_client 必须只创建一个 Milvus 客户端（双检锁的懒加载单例）。"""
    import starforge.core.store as S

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
    import starforge.core.cache as C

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
    """并发首次调用 _embed 只应创建一个 OpenAI 客户端（调用本身被假客户端吸收）。"""
    import starforge.core.cache as C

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
