"""embedding 的进程内缓存（全部离线，用假客户端）。"""

import pytest
import starforge.core.cache as C

@pytest.fixture
def fake_client(monkeypatch):
    """替掉 embedding 模型，记录每次调用的输入。"""
    seen: list[str] = []

    class FakeEmbeddings:
        def embed_query(self, text):
            seen.append(text)
            # 向量内容与文本长度挂钩，便于验证"不同文本拿到不同向量"
            return [len(text)] * 4

    monkeypatch.setattr(C, "_embed_model", FakeEmbeddings())
    C._embed_cached.cache_clear()
    yield seen
    C._embed_cached.cache_clear()

def test_same_text_hits_cache(fake_client):
    a = C._embed("木星大红斑")
    b = C._embed("木星大红斑")
    assert fake_client == ["木星大红斑"], f"同文本应只调一次，实际 {fake_client}"
    assert a == b

def test_different_text_misses_cache(fake_client):
    C._embed("木星大红斑")
    C._embed("土星环")
    assert fake_client == ["木星大红斑", "土星环"]

def test_returned_list_is_a_copy(fake_client):
    """调用方拿到的是副本（防调用方改坏缓存）。"""
    first = C._embed("木星大红斑")
    first[0] = 999.0
    second = C._embed("木星大红斑")
    assert second[0] != 999.0, "缓存被调用方改坏了"

def test_empty_text_is_cacheable(fake_client):
    C._embed("")
    C._embed("")
    assert fake_client == [""]


def test_empty_cache_does_not_embed(redis_cache, monkeypatch):
    calls = []
    monkeypatch.setattr(C, "_embed", lambda q: calls.append(q))
    assert C.qa_get("u1", "你好", deletion_revision=0) is None
    assert C.semantic_get("你好") is None
    assert calls == []


def test_cache_info_reports_hits(fake_client):
    for _ in range(3):
        C._embed("木星大红斑")
    info = C._embed_cached.cache_info()
    assert (info.misses, info.hits) == (1, 2)


def test_semantic_stats_hit_and_best_score(redis_cache):
    C.semantic_set("太阳问题", "太阳资料", 60)
    result, stats = C.semantic_get_stats("另一个问题")
    assert result == "太阳资料"
    assert stats["hit"] and stats["candidates"] == 1
    assert stats["best"] == pytest.approx(1.0)
    assert stats["nearest"] == "太阳问题"
    assert stats["mode"] == "semantic_hit"


def test_semantic_miss_keeps_nearest_score(redis_cache, monkeypatch):
    C.semantic_set("太阳问题", "太阳资料", 60)
    monkeypatch.setattr(C, "_embed", lambda q: [0.0, 1.0, 0.0])
    result, stats = C.semantic_get_stats("不相关的问题")
    assert result is None and not stats["hit"]
    assert stats["best"] == 0.0
    assert stats["nearest"] == "太阳问题"


def test_semantic_embed_failure_is_visible(redis_cache, monkeypatch):
    C.semantic_set("太阳问题", "太阳资料", 60)
    def fail(_):
        raise RuntimeError("embedding down")
    monkeypatch.setattr(C, "_embed", fail)
    result, stats = C.semantic_get_stats("另一个问题")
    assert result is None and stats["embed_fail"]
    assert stats["mode"] == "embed_error"
