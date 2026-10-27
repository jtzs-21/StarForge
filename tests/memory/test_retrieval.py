"""混合检索管线：双路召回 + RRF 融合 + 去重 + 重排（全部离线）。

策略移植自 `FastAPI_in_LangChain` 的 `embkb/retrieval`：
稠密 + BM25 两路召回 → RRF 融合 → 重排切噪音 → 同主题限条数。
"""

import pytest

import starforge.sources.retrieval as R


class _Client:
    """假 Milvus：按 `anns_field` 返回预置命中，可指定某一路抛错。"""

    def __init__(self, dense=None, sparse=None, dense_raises=False, sparse_raises=False):
        self.dense = dense or []
        self.sparse = sparse or []
        self.dense_raises = dense_raises
        self.sparse_raises = sparse_raises
        self.calls = []

    def search(self, **kw):
        self.calls.append(kw)
        if kw.get("anns_field") == "vectors":
            if self.dense_raises:
                raise RuntimeError("dense 挂了")
            return [self._hits(self.dense)]
        if self.sparse_raises:
            raise RuntimeError("sparse 挂了")
        return [self._hits(self.sparse)]

    @staticmethod
    def _hits(rows):
        return [{"id": doc_id, "distance": 0.8,
                 "entity": {"id": doc_id, "text": text, "metadata": {"topic": topic}}}
                for doc_id, text, topic in rows]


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

def test_a_document_hit_by_both_channels_comes_first(patched):
    """RRF 的核心：两路都靠前的文档，必须压过只在一路里靠前的。"""
    patched(_Client(dense=[("a", "甲", "T1"), ("b", "乙", "T2")],
                    sparse=[("c", "丙", "T3"), ("b", "乙", "T2")]))

    rows = R.hybrid_recall("问题", user_id="u1", recall_n=10)

    assert [r["id"] for r in rows][0] == "b", rows
    assert rows[0]["cosine"] == 0.8, "两路都命中时要保留余弦分"


def test_a_lexical_only_hit_has_no_cosine(patched):
    """纯 BM25 命中没有余弦分，必须记 None —— 记 0 会被下游当成"极不相关"误杀。"""
    patched(_Client(dense=[("a", "甲", "T1")], sparse=[("c", "丙", "T3")]))

    rows = {r["id"]: r for r in R.hybrid_recall("问题", user_id="u1", recall_n=10)}

    assert rows["c"]["cosine"] is None, rows["c"]
    assert rows["c"]["sparse_rank"] == 1, rows["c"]


def test_recall_carries_the_user_filter(patched):
    """两路都必须带用户过滤 —— 记忆是私有的，漏一个 filter 就串库。"""
    client = patched(_Client(dense=[("a", "甲", "T1")], sparse=[("a", "甲", "T1")]))

    R.hybrid_recall("问题", user_id="u9", recall_n=8)

    assert len(client.calls) == 2, client.calls
    for call in client.calls:
        assert call["filter"] == 'metadata["user_id"] == "u9"', call
        assert call["limit"] == 8, call


def test_one_channel_failing_still_returns_the_other(patched):
    """稠密挂了就只用 BM25（反之亦然）—— 单路故障不该让整次检索空手而归。"""
    patched(_Client(dense_raises=True, sparse=[("c", "丙", "T3")]))

    rows = R.hybrid_recall("问题", user_id="u1", recall_n=5)

    assert [r["id"] for r in rows] == ["c"], rows


def test_the_recall_is_bounded_by_recall_n(patched):
    many = [(f"id{i}", f"文本{i}", "T") for i in range(30)]
    client = patched(_Client(dense=many, sparse=many))

    R.hybrid_recall("问题", user_id="u1", recall_n=7)

    assert all(c["limit"] == 7 for c in client.calls), client.calls


# ── 去重（同主题限条数）──────────────────────────────────────────────────

def test_diversify_caps_rows_per_topic():
    """一个 136 条的大主题会把别的话题整个挤掉 —— 同一主题最多留 4 条。"""
    rows = [{"topic": "大主题", "text": str(i)} for i in range(6)]
    rows.append({"topic": "别的话题", "text": "x"})

    out = R.diversify(rows)

    assert [r["text"] for r in out] == ["0", "1", "2", "3", "x"], out


def test_the_pipeline_knobs_are_the_agreed_values():
    """把拍板的三个数钉住：重排阈值 0.7、同主题 4 条、重排常开（没有开关）。"""
    assert R.RERANK_MIN == 0.7
    assert R.MAX_PER_TOPIC == 4


def test_diversify_respects_an_explicit_cap():
    rows = [{"topic": "T", "text": "1"}, {"topic": "T", "text": "2"}, {"topic": "T", "text": "3"}]
    assert [r["text"] for r in R.diversify(rows, max_per_topic=2)] == ["1", "2"]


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
