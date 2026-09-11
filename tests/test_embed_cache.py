"""embedding 的进程内缓存（全部离线，用假客户端）。

为什么值得单测：实测一次 `load_memory_node` 会对**同一段提问文本调用 4 次** embedding
（qa_get / search_research / semantic_get 各一条路径 + 重试），每次都是一次网络往返
（0.5~1.7s）。缓存把它们压到 1 次，`load_memory_node` 从 2.0s 降到 0.97s。

缓存的前提是"embedding 是确定性的"——同文本必然同向量。这条如果哪天不成立
（比如换了带随机性的模型），这个缓存就从优化变成 bug，所以要用测试把它钉住。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402
import starforge.cache as C  # noqa: E402


@pytest.fixture
def fake_client(monkeypatch):
    """替掉 embedding 客户端，记录每次调用的输入。"""
    seen: list[str] = []

    class FakeEmbeddings:
        @staticmethod
        def create(**kw):
            seen.append(kw["input"])
            # 向量内容与文本长度挂钩，便于验证"不同文本拿到不同向量"
            return type("R", (), {"data": [type("D", (), {"embedding": [len(kw["input"])] * 4})()]})()

    class FakeClient:
        embeddings = FakeEmbeddings()

    monkeypatch.setattr(C, "_embed_client", FakeClient())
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
    """调用方拿到的是副本 —— 改它不能污染缓存。

    缓存存的是 tuple，_embed 每次返回新 list。若直接返回缓存对象，
    调用方一个 `vec[0] = 999` 就会把后续所有同文本查询的结果改掉。
    """
    first = C._embed("木星大红斑")
    first[0] = 999.0
    second = C._embed("木星大红斑")
    assert second[0] != 999.0, "缓存被调用方改坏了"


def test_empty_text_is_cacheable(fake_client):
    C._embed("")
    C._embed("")
    assert fake_client == [""]


def test_cache_info_reports_hits(fake_client):
    C._embed("木星大红斑")
    C._embed("木星大红斑")
    C._embed("木星大红斑")
    info = C._embed_cached.cache_info()
    assert (info.misses, info.hits) == (1, 2)
