"""embedding 的进程内缓存（全部离线，用假客户端）。

为什么值得单测：实测一次 `load_memory_node` 会对**同一段提问文本调用 4 次** embedding
（qa_get / search_research / semantic_get 各一条路径 + 重试），每次都是一次网络往返
（0.5~1.7s）。缓存把它们压到 1 次，`load_memory_node` 从 2.0s 降到 0.97s。

> **2026-09-13 补记：上面这个"压到 1 次"当时只覆盖了 `cache._embed` 这条路径。**
> `search_research` 改成走 mem0 之后，**mem0 自带的 embedding client 完全没有缓存**
> —— 实测同一句话连嵌 5 次是 3.078 / 1.359 / 0.620 / 0.606 / 0.808 秒，
> 每次都真的走网络。于是那"1 次"又变回"2 次"，用户侧首字从 ~2s 回到 ~8s。
> 现在 `memory._get_memory()` 会把 mem0 的 `embedding_model.embed` /
> `embed_batch` 也指到 `cache._embed`（见 `tests/test_mem0_compat.py::
> test_mem0_embedding_routed_through_our_cache`）。**两处改动互为前提，别只回退一处。**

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


def test_qa_get_does_not_embed_when_cache_is_empty(monkeypatch):
    """**缓存里一条都没有时，`qa_get` 不该付 embedding。**

    实测背景（2026-09-13）：`qa:` 前缀下 0 个键，而 `qa_get` 仍然先花
    0.6~5.5 秒把提问嵌入、再拿它去和"0 条"比对 —— 一次问候的首字延迟
    （~8s）里有一大半花在这上面。缓存本来就是"命中才省钱"，没有候选
    连嵌入都不该做。

    修法：先 scan 出候选，`if not entries: return None` 再嵌入。
    """
    calls = []

    class FakeRedis:
        @staticmethod
        def scan_iter(_pattern):
            return iter([])                      # 缓存是空的

    monkeypatch.setattr(C, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(C, "_get_redis", lambda: FakeRedis())
    monkeypatch.setattr(C, "_embed", lambda q: (calls.append(q), [0.0])[1])

    assert C.qa_get("u1", "你好") is None
    assert calls == [], "缓存为空却仍然嵌入了 —— 那次网络往返纯属浪费"


def test_cache_info_reports_hits(fake_client):
    C._embed("木星大红斑")
    C._embed("木星大红斑")
    C._embed("木星大红斑")
    info = C._embed_cached.cache_info()
    assert (info.misses, info.hits) == (1, 2)
