"""语义缓存开关、精确路径、故障和容量提示。"""
import pytest
import starforge.core.cache as C


@pytest.mark.parametrize("kind", ["qa", "semantic"])
def test_switch_stops_reads_and_writes(redis_cache, kind):
    r, _ = redis_cache
    write = lambda q: C.qa_set("u", q, "正文", deletion_revision=0) if kind == "qa" else C.semantic_set(q, "正文", 60)
    read = lambda q: C.qa_get("u", q, deletion_revision=0) if kind == "qa" else C.semantic_get(q)
    write("已缓存")
    assert read("已缓存") is not None
    C.set_semantic_cache(False)
    before = dict(r.data)
    write("新问题")
    assert read("已缓存") is None and r.data == before
    C.set_semantic_cache(True)
    assert read("已缓存") is not None


@pytest.mark.parametrize("kind", ["qa", "semantic"])
def test_exact_hit_does_not_embed_or_query_index(redis_cache, monkeypatch, kind):
    r, idx = redis_cache
    if kind == "qa":
        C.qa_set("u", "相同问题", "正文", deletion_revision=0)
    else:
        C.semantic_set("相同问题", "正文", 60)
    def unexpected(*args):
        pytest.fail("exact hit performed semantic work")
    monkeypatch.setattr(C, "_embed", unexpected)
    monkeypatch.setattr(C, "_get_index", unexpected)
    out = C.qa_get("u", "相同问题", deletion_revision=0) if kind == "qa" else C.semantic_get("相同问题")
    assert out is not None and not idx.queries
    assert not any(call[0] == "scan" for call in r.calls)


def test_semantic_read_never_scans_the_keyspace(redis_cache):
    r, _ = redis_cache
    for n in range(5):
        C.semantic_set(f"问题{n}", f"正文{n}", 60)
    assert C.semantic_get("新问法") is not None
    assert not any(call[0] in ("scan", "get") for call in r.calls)


def test_connection_error_is_a_miss(redis_cache, monkeypatch):
    r, _ = redis_cache
    def fail(*args):
        raise ConnectionError("redis unavailable")
    monkeypatch.setattr(r, "hget", fail)
    assert C.qa_get("u", "问题", deletion_revision=0) is None
    result, stats = C.semantic_get_stats("问题")
    assert result is None and stats["mode"] == "error"


def test_index_failure_keeps_exact_cache_usable(redis_cache, monkeypatch):
    monkeypatch.setattr(C, "_get_index", lambda: None)
    C.qa_set("u", "问题", "正文", deletion_revision=0)
    assert C.qa_get("u", "问题", deletion_revision=0)["memory_text"] == "正文"
    assert C.qa_get("u", "别的问题", deletion_revision=0) is None


def test_bad_nearest_candidate_does_not_hide_a_valid_one(redis_cache, monkeypatch):
    _, idx = redis_cache
    from redisvl.query import CountQuery
    def query(q):
        if isinstance(q, CountQuery):
            return 2
        return [{"body": "not json", "vector_distance": 0},
                {"body": '{"result":"有效正文","query":"原问题"}', "vector_distance": 0.1}]
    monkeypatch.setattr(idx, "query", query)
    assert C.semantic_get("另一个问题") == "有效正文"


def test_eviction_warning_does_not_promise_session_protection(monkeypatch, caplog):
    class R:
        def config_get(self, name):
            return {name: "volatile-ttl" if name == "maxmemory-policy" else 1024}
    monkeypatch.setattr(C, "_get_redis", lambda: R())
    monkeypatch.setattr(C, "shared_instance", lambda: True)
    with caplog.at_level("WARNING"):
        C.warn_if_eviction_unsafe()
    assert "也可能淘汰" in caplog.text
    assert "最后" not in caplog.text


def test_eviction_selfcheck_survives_denied_config(monkeypatch):
    class R:
        def config_get(self, name):
            raise RuntimeError("NOPERM")
    monkeypatch.setattr(C, "_get_redis", lambda: R())
    C.warn_if_eviction_unsafe()
