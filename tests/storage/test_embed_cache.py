"""embedding 复用和精确缓存的离线回归。"""

import json

import pytest
import starforge.core.cache as C


@pytest.fixture
def client(monkeypatch):
    calls = []
    class Embeddings:
        def create(self, **kw):
            calls.append(kw["input"])
            return type("Response", (), {"data": [type("Item", (), {"embedding": [1.0, 0.0]})()]})()
    monkeypatch.setattr(C, "_embed_client", type("Client", (), {"embeddings": Embeddings()})())
    C._embed_cached.cache_clear()
    yield calls
    C._embed_cached.cache_clear()


def test_embedding_is_reused_and_returned_as_copy(client):
    a = C._embed("木星")
    a[0] = 99
    assert C._embed("木星") == [1.0, 0.0]
    assert client == ["木星"]
    C._embed("土星")
    assert client == ["木星", "土星"]


@pytest.fixture
def redis(monkeypatch):
    class Redis:
        def __init__(self):
            self.data = {}
            self.reads = 0
        def get(self, key):
            self.reads += 1
            return self.data.get(key)
        def set(self, key, value, ex=None):
            self.data[key] = value
        def scan_iter(self, *args, **kwargs):
            raise AssertionError("热路径不应全量扫描")
    r = Redis()
    monkeypatch.setattr(C, "_get_redis", lambda: r)
    monkeypatch.setattr(C, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(C, "_embed", lambda _: pytest.fail("精确缓存不应计算 embedding"))
    return r


def test_exact_search_cache_uses_one_get(redis):
    C.semantic_set("北京今晚", "北京资料", ttl=60)
    result, stats = C.semantic_get_stats("北京今晚")
    assert result == "北京资料"
    assert stats["hit"] and stats["best"] == 1.0
    assert stats["candidates"] == 1
    assert stats["nearest"] == "北京今晚"
    assert redis.reads == 1


def test_similar_query_never_reuses_other_city(redis):
    C.semantic_set("北京今晚", "北京资料", ttl=60)
    result, stats = C.semantic_get_stats("上海今晚")
    assert result is None
    assert stats["candidates"] == 0 and stats["best"] is None


def test_qa_keeps_real_score_and_user_scope(redis):
    C.qa_set("a", "木星", "事实", score=0.76)
    assert C.qa_get("a", "木星")["score"] == 0.76
    assert C.qa_get("b", "木星") is None
    assert C.qa_get("a", "木星的新问题") is None


def test_empty_or_malformed_cache_is_a_miss(redis):
    assert C.qa_get("a", "q") is None
    redis.data[C.SEMANTIC_PREFIX + C._key_hash("q")] = "{broken"
    assert C.semantic_get("q") is None


def test_redis_failure_is_a_miss(monkeypatch):
    def broken():
        raise RuntimeError("Redis 离线")
    monkeypatch.setattr(C, "_get_redis", broken)
    assert C.qa_get("a", "q") is None
    assert C.semantic_get("q") is None
    C.qa_set("a", "q", "text")
    C.semantic_set("q", "text", ttl=60)
