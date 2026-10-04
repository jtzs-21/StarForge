"""embedding 的进程内缓存（全部离线，用假客户端）。

一次 `load_memory_node` 会对**同一段提问文本调用 4 次** embedding（qa_get /
search_research / semantic_get 各一条路径 + 重试），每次都是一次网络往返；缓存把它们
压到 1 次。但缓存只覆盖 `cache._embed`，而 `search_research` 走 mem0，**mem0 自带的
embedding client 完全没有缓存** —— 同一句话连嵌 5 次就是 5 次网络往返。所以
`memory._get_memory()` 把 mem0 的 `embedding_model.embed` / `embed_batch` 也指到
`cache._embed`（见 `tests/test_mem0_compat.py`）。**两处改动互为前提，别只回退一处。**

缓存的前提是"embedding 是确定性的"（同文本必然同向量）；哪天不成立，它就从优化变成
bug，所以要用测试把它钉住。
"""

import pytest
import starforge.core.cache as C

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
    """调用方拿到的是副本 —— 缓存存 tuple、_embed 每次返回新 list，不然调用方一个
    `vec[0] = 999` 就会改掉后续所有同文本查询的结果。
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

    `qa:` 前缀下 0 个键，`qa_get` 却仍然先把提问嵌入、再拿去和"0 条"比对 —— 缓存本来
    就是"命中才省钱"，没有候选连嵌入都不该做。修法：先 scan 出候选，
    `if not entries: return None` 再嵌入。"""
    calls = []

    class FakeRedis:
        @staticmethod
        def scan_iter(_pattern, count=None):
            return iter([])                      # 缓存是空的

    monkeypatch.setattr(C, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(C, "_get_redis", lambda: FakeRedis())
    monkeypatch.setattr(C, "_embed", lambda q: (calls.append(q), [0.0])[1])

    assert C.qa_get("u1", "你好") is None
    assert calls == [], "缓存为空却仍然嵌入了 —— 那次网络往返纯属浪费"

def test_semantic_get_does_not_embed_when_cache_is_empty(monkeypatch):
    """同 `qa_get`：`semantic:` 下一条都没有时，不该付 embedding。

    `semantic_get(request)` 在 `load_memory_node` 里**每轮无条件执行**（在 L1/L2
    分支之外），而 `semantic:` 只在 `search_web` 成功后写入、TTL 1 小时 ——
    所以"空缓存"是常态而非边界。"""
    calls = []

    class FakeRedis:
        @staticmethod
        def scan_iter(_pattern, count=None):
            return iter([])                      # 缓存是空的

    monkeypatch.setattr(C, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(C, "_get_redis", lambda: FakeRedis())
    monkeypatch.setattr(C, "_embed", lambda q: (calls.append(q), [0.0])[1])

    assert C.semantic_get("你好") is None
    assert calls == [], "缓存为空却仍然嵌入了 —— 那次网络往返纯属浪费"

def test_cache_info_reports_hits(fake_client):
    C._embed("木星大红斑")
    C._embed("木星大红斑")
    C._embed("木星大红斑")
    info = C._embed_cached.cache_info()
    assert (info.misses, info.hits) == (1, 2)

# ── L3 命中遥测（第三轮评审 P2：把"键不匹配"从假设变成可测量） ─────────────

def _fake_semantic_redis(monkeypatch, entries_by_key):
    """桩出 semantic_get_stats 需要的 Redis 形状：scan_iter 出键、get 出 JSON。"""
    class FakeRedis:
        @staticmethod
        def scan_iter(_pattern, count=None):
            return iter(entries_by_key.keys())

        @staticmethod
        def get(key):
            return entries_by_key[key]

    monkeypatch.setattr(C, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(C, "_get_redis", lambda: FakeRedis())


def test_semantic_stats_hit_and_best_score(monkeypatch):
    """命中：返回结果 + best=真实余弦（供遥测展示）。"""
    _fake_semantic_redis(monkeypatch, {
        "semantic:a": C.json.dumps({"emb": [1.0, 0.0], "result": "太阳资料"},
                                   ensure_ascii=False),
    })
    monkeypatch.setattr(C, "_embed", lambda q: [1.0, 0.0])   # 与条目同向 → sim=1.0

    result, stats = C.semantic_get_stats("木星大红斑")
    assert result == "太阳资料"
    assert stats["hit"] is True and stats["candidates"] == 1
    assert abs(stats["best"] - 1.0) < 1e-9 and stats["threshold"] == 0.7


def test_semantic_stats_miss_keeps_best_below_threshold(monkeypatch):
    """未命中：**best 仍要记真实分数** —— 这正是遥测要回答的
    "差一点过阈"场景。原实现在阈值内才更新 best_sim，未过阈的分数会丢。"""
    _fake_semantic_redis(monkeypatch, {
        "semantic:a": C.json.dumps({"emb": [1.0, 0.0], "result": "太阳资料"}),
        "semantic:b": C.json.dumps({"emb": [0.0, 1.0], "result": "无关资料"}),
    })
    # 查询向量与 a 反向（sim=-1）、与 b 正交（sim=0）→ 最高 0.0，低于阈值
    monkeypatch.setattr(C, "_embed", lambda q: [-1.0, 0.0])

    result, stats = C.semantic_get_stats("差一点的查询")
    assert result is None and stats["hit"] is False
    assert stats["best"] == 0.0, "未过阈的最高分必须留下（0.0 = 与 b 正交）"
    assert stats["candidates"] == 2


def test_semantic_stats_empty_candidates_no_embed(monkeypatch):
    calls = []
    _fake_semantic_redis(monkeypatch, {})
    monkeypatch.setattr(C, "_embed", lambda q: (calls.append(q), [0.0])[1])

    result, stats = C.semantic_get_stats("你好")
    assert result is None and stats["candidates"] == 0
    assert stats["hit"] is False and stats["best"] is None
    assert calls == [], "空候选不该付 embedding"


def test_semantic_stats_reports_nearest_query(monkeypatch):
    """最近候选的**原始查询词**要能取出来 —— 分数只能证明相似度不足，
    两边的词摆在一起才可能把根因看死（旧条目无 query 字段记 "?" 兼容）。"""
    _fake_semantic_redis(monkeypatch, {
        "semantic:a": C.json.dumps({"emb": [1.0, 0.0], "result": "资料",
                                    "query": "火星直径是多少公里"}),
        "semantic:b": C.json.dumps({"emb": [0.0, 1.0], "result": "别的"}),
    })
    monkeypatch.setattr(C, "_embed", lambda q: [0.0, 1.0])   # 与 b 同向 → 最近=b

    _, stats = C.semantic_get_stats("火星有多大")
    assert stats["nearest"] == "?", "旧条目无 query 字段应回退 '?'"

    monkeypatch.setattr(C, "_embed", lambda q: [1.0, 0.0])   # 改与 a 同向
    _, stats = C.semantic_get_stats("火星有多大")
    assert stats["nearest"] == "火星直径是多少公里", stats["nearest"]
