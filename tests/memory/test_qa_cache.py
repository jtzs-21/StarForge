"""问答缓存的向量索引：不再全表扫描（全部离线）。"""

import json

import pytest

import starforge.core.cache as C


class _FakeRedis:
    def __init__(self, data=None):
        self.data = dict(data or {})

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value

    def scan_iter(self, pattern, count=None):
        prefix = pattern.rstrip("*")
        return [k for k in list(self.data) if k.startswith(prefix)]


class _FakeIndex:
    def __init__(self, hits=None):
        self.hits = hits or []
        self.loaded: list = []
        self.dropped: list = []
        self.queries: list = []

    def load(self, data, id_field=None, ttl=None):
        self.loaded.append((list(data), ttl))

    def query(self, q):
        self.queries.append(q)
        return self.hits

    def drop_documents(self, ids):
        self.dropped.append(list(ids))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(C, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(C, "_embed", lambda q: [0.1] * 4)
    monkeypatch.setattr(C, "_qa_state", {"index": None, "dims": None, "broken": False})
    yield


def _payload(**kw):
    base = {"query": "问句", "memory_text": "- 一条记忆", "old_memory": "",
            "old_topic": "", "topics": []}
    base.update(kw)
    return json.dumps(base, ensure_ascii=False)


# ── 写入 ──────────────────────────────────────────────────────────────────

def test_qa_set_writes_a_pointer_not_the_body(monkeypatch):
    """索引里只放 user/ref/向量 —— 正文留在原来的 JSON key 里，别把索引撑大。"""
    redis = _FakeRedis()
    idx = _FakeIndex()
    monkeypatch.setattr(C, "_get_redis", lambda: redis)
    monkeypatch.setattr(C, "_qa_index", lambda dims: idx)

    C.qa_set("u1", "木星大红斑是什么", "长" * 2000)

    rows, ttl = idx.loaded[0]
    assert rows[0]["user"] == "u1"
    assert rows[0]["ref"].startswith(C.QA_PREFIX)
    assert set(rows[0]) == {"id", "user", "ref", "emb"}, rows[0]
    assert ttl == C.QA_TTL
    assert "长" * 2000 in list(redis.data.values())[0], "正文没写进原 key"


def test_qa_set_survives_a_broken_index(monkeypatch):
    """索引写失败不能影响缓存本身（正文照样写）。"""
    redis = _FakeRedis()
    monkeypatch.setattr(C, "_get_redis", lambda: redis)

    class _Boom:
        def load(self, *a, **kw):
            raise RuntimeError("索引挂了")

    monkeypatch.setattr(C, "_qa_index", lambda dims: _Boom())

    C.qa_set("u1", "问句", "正文")      # 不抛就算过
    assert any("正文" in v for v in redis.data.values())


# ── 读取 ──────────────────────────────────────────────────────────────────

def _hit(ref, distance):
    return {"id": ref.split(":")[-1], "ref": ref, "vector_distance": distance}


def test_qa_get_hits_through_the_index(monkeypatch):
    key = f"{C.QA_PREFIX}u1:abc"
    redis = _FakeRedis({key: _payload()})
    idx = _FakeIndex([_hit(key, 0.1)])          # 距离 0.1 → 相似度 0.9
    monkeypatch.setattr(C, "_get_redis", lambda: redis)
    monkeypatch.setattr(C, "_qa_index", lambda dims: idx)

    out = C.qa_get("u1", "木星大红斑是什么")

    assert out["memory_text"] == "- 一条记忆"
    assert abs(out["sim"] - 0.9) < 1e-6, out["sim"]


def test_qa_get_misses_below_the_threshold(monkeypatch):
    key = f"{C.QA_PREFIX}u1:abc"
    redis = _FakeRedis({key: _payload()})
    monkeypatch.setattr(C, "_get_redis", lambda: redis)
    monkeypatch.setattr(C, "_qa_index", lambda dims: _FakeIndex([_hit(key, 0.5)]))

    assert C.qa_get("u1", "不相关的问题", threshold=0.7) is None


def test_qa_get_drops_a_pointer_whose_body_expired(monkeypatch):
    """索引条目还在、正文 key 已过期：当 miss，顺手清掉指针。"""
    key = f"{C.QA_PREFIX}u1:gone"
    redis = _FakeRedis({})
    idx = _FakeIndex([_hit(key, 0.05)])
    monkeypatch.setattr(C, "_get_redis", lambda: redis)
    monkeypatch.setattr(C, "_qa_index", lambda dims: idx)

    assert C.qa_get("u1", "任意") is None
    assert idx.dropped, "过期指针没清"


def test_qa_get_falls_back_to_scanning_when_the_index_is_unavailable(monkeypatch):
    """没有 RediSearch / 建索引失败时退回老实现，功能不受影响。"""
    key = f"{C.QA_PREFIX}u1:old"
    redis = _FakeRedis({key: _payload(emb=[0.1] * 4)})
    monkeypatch.setattr(C, "_get_redis", lambda: redis)
    monkeypatch.setattr(C, "_qa_index", lambda dims: None)

    out = C.qa_get("u1", "任意问题")

    assert out is not None and out["memory_text"] == "- 一条记忆", out


def test_the_scan_fallback_only_sees_this_users_entries(monkeypatch):
    redis = _FakeRedis({
        f"{C.QA_PREFIX}u1:a": _payload(emb=[0.1] * 4),
        f"{C.QA_PREFIX}u2:b": _payload(emb=[0.1] * 4, memory_text="- 别人的记忆"),
    })
    monkeypatch.setattr(C, "_get_redis", lambda: redis)
    monkeypatch.setattr(C, "_qa_index", lambda dims: None)

    out = C.qa_get("u1", "任意问题")

    assert out["memory_text"] == "- 一条记忆", "扫描兜底串了别人的库"
