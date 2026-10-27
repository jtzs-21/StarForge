"""混合检索管线：双路召回 + RRF 融合 + 去重 + 重排（全部离线）。

策略移植自 `FastAPI_in_LangChain` 的 `embkb/retrieval`：
稠密 + BM25 两路召回 → RRF 融合 → 重排切噪音 → 同主题限条数。
"""

import pytest

import starforge.sources.retrieval as R


class _Client:
    """假 Milvus：模拟**服务端** hybrid_search（融合序由 `fused` 给）+ 稠密 search（拿 cosine）。

    对齐源项目 `embkb/retrieval/vectorstore.py` 的调用形状：
    `client.hybrid_search(reqs=[AnnSearchRequest x2], ranker=RRFRanker)` 一次融合，
    `_cosine_scores` 再单独跑一次稠密拿余弦（hybrid_search 的 distance 是 RRF 分不是余弦）。
    """

    def __init__(self, fused=None, dense=None, hybrid_raises=False, dense_raises=False):
        # fused: hybrid_search 返回的**融合序**命中 [(id, text, topic), ...]
        # dense: 稠密通道的命中（给 _cosine_scores 用）—— 不在里面的算纯词面命中
        self.fused = fused or []
        self.dense = dense if dense is not None else fused or []
        self.hybrid_raises = hybrid_raises
        self.dense_raises = dense_raises
        self.calls = []

    def hybrid_search(self, **kw):
        self.calls.append(("hybrid", kw))
        if self.hybrid_raises:
            raise RuntimeError("hybrid 挂了")
        return [self._hits(self.fused)]

    def search(self, **kw):
        self.calls.append(("search", kw))
        if self.dense_raises:
            raise RuntimeError("dense 挂了")
        return [self._hits(self.dense)]

    @staticmethod
    def _hits(rows):
        return [{"id": doc_id, "distance": 0.8,
                 "entity": {"id": doc_id, "text": text, "metadata": {"topic": topic}}}
                for doc_id, text, topic in rows]


@pytest.fixture(autouse=True)
def _clear_rerank_cache():
    """`_cached_rerank` 是模块级 lru_cache，不清理的话上一条用例的成功结果会被下一条命中。"""
    R._cached_rerank.cache_clear()
    yield
    R._cached_rerank.cache_clear()


@pytest.fixture
def patched(monkeypatch):
    """把 store / 嵌入 / 重排全都换成假的。"""
    holder = {}

    def install(client):
        holder["client"] = client
        monkeypatch.setattr(R.store, "get_client", lambda: client)
        monkeypatch.setattr(R, "_embed", lambda q: [0.1] * 4)
        monkeypatch.setattr(R.time, "sleep", lambda _s: None)
        return client

    return install


# ── 双路召回 + RRF ────────────────────────────────────────────────────────

def test_the_server_fusion_order_is_honoured(patched):
    """融合序来自服务端 `hybrid_search`（RRFRanker），本地不再算 RRF。"""
    patched(_Client(fused=[("b", "乙", "T2"), ("a", "甲", "T1"), ("c", "丙", "T3")],
                    dense=[("b", "乙", "T2"), ("a", "甲", "T1")]))

    rows = R.hybrid_recall("问题", user_id="u1", recall_n=10)

    assert [r["id"] for r in rows] == ["b", "a", "c"], rows
    assert rows[0]["cosine"] == 0.8, "稠密通道也命中的要保留余弦分"


def test_a_lexical_only_hit_has_no_cosine(patched):
    """纯 BM25 命中（稠密没进）没有余弦分，必须记 None —— 记 0 会被下游当成\"极不相关\"误杀。"""
    patched(_Client(fused=[("a", "甲", "T1"), ("c", "丙", "T3")],
                    dense=[("a", "甲", "T1")]))

    rows = {r["id"]: r for r in R.hybrid_recall("问题", user_id="u1", recall_n=10)}

    assert rows["a"]["cosine"] == 0.8, rows["a"]
    assert rows["c"]["cosine"] is None, rows["c"]


def test_recall_carries_the_user_filter(patched):
    """混合检索与余弦查询都必须带用户过滤 —— 记忆是私有的，漏一个就串库。"""
    client = patched(_Client(fused=[("a", "甲", "T1")], dense=[("a", "甲", "T1")]))

    R.hybrid_recall("问题", user_id="u9", recall_n=8)

    kinds = [k for k, _ in client.calls]
    assert kinds == ["hybrid", "search"], f"应当是 hybrid_search + _cosine_scores: {kinds}"
    hybrid_kw = client.calls[0][1]
    for req in hybrid_kw["reqs"]:
        assert req.expr == 'metadata["user_id"] == "u9"', f"AnnSearchRequest 漏了用户过滤: {req}"
        assert req.limit == 8, req
    cosine_kw = client.calls[1][1]
    assert cosine_kw["filter"] == 'metadata["user_id"] == "u9"', cosine_kw


def test_hybrid_falling_back_to_pure_bm25(monkeypatch):
    """hybrid_search 挂了就退回纯 BM25 —— 单点故障不该让整次检索空手而归。"""
    client = _Client(fused=[], hybrid_raises=True)

    def sparse_search(**kw):
        client.calls.append(("search", kw))
        return [client._hits([("c", "丙", "T3")])]

    client.search = sparse_search
    monkeypatch.setattr(R.store, "get_client", lambda: client)
    monkeypatch.setattr(R, "_embed", lambda q: [0.1] * 4)

    rows = R.hybrid_recall("问题", user_id="u1", recall_n=5)

    assert [r["id"] for r in rows] == ["c"], rows


def test_the_recall_is_bounded_by_recall_n(patched):
    many = [(f"id{i}", f"文本{i}", "T") for i in range(30)]
    client = patched(_Client(fused=many[:7], dense=many[:7]))

    R.hybrid_recall("问题", user_id="u1", recall_n=7)

    hybrid_kw = client.calls[0][1]
    assert all(req.limit == 7 for req in hybrid_kw["reqs"]), hybrid_kw
    assert hybrid_kw["limit"] == 7, hybrid_kw


# ── 去重（同主题限条数）──────────────────────────────────────────────────

def test_diversify_prefers_rows_from_fewer_topics():
    """同一主题达上限后**不直接砍掉**，而是先补主题数少的、再回填（照搬源项目 `_diversify_hits`）。"""
    rows = [{"topic": "大主题", "text": str(i)} for i in range(6)]
    rows.append({"topic": "别的话题", "text": "x"})

    out = R.diversify(rows, max_per_topic=4)

    # 顺序：大主题前 4 条 → 别的话题（主题数少，优先补）→ 大主题剩下的回填
    assert [r["text"] for r in out] == ["0", "1", "2", "3", "x", "4", "5"], out
    assert len(out) == 7, "回填后一条都不丢（要砍由调用方按 top_k 切）"


def test_the_pipeline_knobs_are_the_agreed_values():
    """把拍板的三个数钉住：重排阈值 0.7、同主题 4 条、重排常开（没有开关）。"""
    assert R.RERANK_MIN == 0.7
    assert R.MAX_PER_TOPIC == 4


def test_diversify_respects_an_explicit_cap_before_backfilling():
    """上限是**回填前**的约束：先按序选够上限，超出的进 deferred，再按主题数补。"""
    rows = [{"topic": "T", "text": "1"}, {"topic": "T", "text": "2"}, {"topic": "T", "text": "3"}]
    assert [r["text"] for r in R.diversify(rows, max_per_topic=2)] == ["1", "2", "3"]


def test_diversify_keeps_rows_without_a_topic():
    rows = [{"topic": "", "text": "1"}, {"topic": "", "text": "2"}, {"topic": "", "text": "3"}]
    assert len(R.diversify(rows)) == 3


# ── 重排 ──────────────────────────────────────────────────────────────────

def _resp(scores):
    class _R:
        status_code = 200

        @staticmethod
        def json():
            return {"output": {"results": [
                {"index": i, "relevance_score": s} for i, s in enumerate(scores)]}}

    return _R()


def test_rerank_cuts_noise(monkeypatch):
    """纯词面命中的噪音靠重排切掉（实测相关 0.83 / 不相关 0.41）。"""
    class _FakeClient:
        def __init__(self, scores):
            self._scores = scores

        def post(self, *_a, **_kw):
            return _resp(self._scores)

    monkeypatch.setattr(R, "_client", lambda: _FakeClient([0.83, 0.41, 0.9]))
    rows = [{"text": "定义"}, {"text": "费米悖论噪音"}, {"text": "另一条定义"}]

    out = R.rerank("大红斑是什么", rows)

    assert [r["text"] for r in out] == ["另一条定义", "定义"], out
    assert out[0]["rerank_score"] == 0.9


def test_rerank_keeps_at_least_one_row(monkeypatch):
    """全部低于阈值时至少留最相关那条 —— 否则用户看到"无记忆"，其实库里有东西。"""
    class _FakeClient:
        def __init__(self, scores):
            self._scores = scores

        def post(self, *_a, **_kw):
            return _resp(self._scores)

    monkeypatch.setattr(R, "_client", lambda: _FakeClient([0.2, 0.1]))

    out = R.rerank("问题", [{"text": "甲"}, {"text": "乙"}])

    assert len(out) == 1 and out[0]["text"] == "甲", out


def test_rerank_failure_falls_back_to_the_rrf_order(monkeypatch):
    """重排接口挂了不能影响可用性：原顺序返回。"""

    class _Boom:
        def post(self, *_a, **_kw):
            raise RuntimeError("接口挂了")

    monkeypatch.setattr(R, "_client", lambda: _Boom())
    rows = [{"text": "甲"}, {"text": "乙"}]

    assert R.rerank("问题", rows) == rows
