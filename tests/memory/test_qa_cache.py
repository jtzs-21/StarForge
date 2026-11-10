"""QA 的单文档一致性、作用域和失效契约。"""
import pytest
from starforge.core import cache as C
from starforge.config import settings


def test_qa_has_one_authoritative_document(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题", "长" * 2000, old_topic="旧主题", topics=["主题"])
    assert len(r.data) == 1
    row = next(iter(r.data.values()))
    assert "ref" not in row
    assert C.json.loads(row["body"])["memory_text"] == "长" * 2000
    assert len(row["emb"]) == settings.cache_vector_dimensions * 4
    assert len(r.expires) == 1


def test_qa_semantic_lookup_is_scoped_to_user(redis_cache):
    C.qa_set("u1", "原问题", "自己的记忆")
    C.qa_set("u2", "另一个问题", "别人的记忆")
    assert C.qa_get("u1", "新问法")["memory_text"] == "自己的记忆"
    assert C.qa_get("u3", "原问题") is None


def test_search_cache_is_also_scoped(redis_cache):
    C.semantic_set("原问题", "甲的结果", 60, scope="甲")
    assert C.semantic_get("新问法", scope="甲") == "甲的结果"
    assert C.semantic_get("原问题", scope="乙") is None


def test_qa_respects_semantic_threshold(redis_cache, monkeypatch):
    C.qa_set("u", "原问题", "正文")
    monkeypatch.setattr(C, "_embed", lambda q: [0.0, 1.0, 0.0])
    assert C.qa_get("u", "无关问题", 0.7) is None
    assert C.qa_get("u", "无关问题", 0.0)["sim"] == pytest.approx(0.0)


def test_invalidation_deletes_body_and_vector_together(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题一", "失效的正文", topics=["木星,大红斑"])
    C.qa_set("u", "问题二", "保留的正文", old_topic="土星")
    C.invalidate_qa_for_topic("木星,大红斑")
    assert len(r.data) == 1
    assert C.qa_get("u", "问题一")["memory_text"] == "保留的正文"
    C.invalidate_qa_for_topic("土星")
    assert r.data == {}
    assert C.qa_get("u", "问题一") is None


def test_invalidation_falls_back_to_bounded_maintenance(redis_cache, monkeypatch):
    r, _ = redis_cache
    for n in range(140):
        C.qa_set("u", f"问题{n}", "正文", topics=["主题"])
    monkeypatch.setattr(C, "_get_index", lambda: None)
    C.invalidate_qa_for_topic("主题")
    assert not r.data
    assert max(r.batches) <= C._BATCH_SIZE
    assert all(call[2] == C._SCAN_COUNT for call in r.calls if call[0] == "scan")


def test_embedding_failure_replaces_old_vector_atomically(redis_cache, monkeypatch):
    r, _ = redis_cache
    C.qa_set("u", "问题", "旧正文")
    def fail(_):
        raise RuntimeError("embedding down")
    monkeypatch.setattr(C, "_embed", fail)
    C.qa_set("u", "问题", "新正文")
    row = next(iter(r.data.values()))
    assert row["has_vector"] == "0" and "emb" not in row
    assert C.qa_get("u", "问题")["memory_text"] == "新正文"
    assert C.qa_get("u", "类似问题") is None


def test_changed_model_or_policy_cannot_hit_old_cache(redis_cache, monkeypatch):
    C.qa_set("u", "问题", "正文")
    monkeypatch.setattr(settings, "redis_cache_version", "next")
    assert C.qa_get("u", "问题") is None


def test_clearing_cache_includes_old_vectors_and_preserves_sessions(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题", "正文")
    r.data.update({"qa:old": "x", "qavec:old": {}, "semantic:old": "x",
                   "mem:old": "x", "checkpoint:keep": "session"})
    assert C.clear_caches() == 5
    assert r.data == {"checkpoint:keep": "session"}


def test_clearing_cache_preserves_coordination_keys_and_other_namespaces(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题", "记忆")
    C.semantic_set("问题", "搜索", 60)
    previous = C._prefix().replace(C._fingerprint(), "previous")
    r.data[previous + "qa:user:query"] = {"body": "old version"}
    preserved = {
        settings.redis_cache_namespace + ":lease:asks": {"active": 1},
        settings.redis_cache_namespace + ":lease:search:query": "owner",
        settings.redis_cache_namespace + ":metadata:keep": "metadata",
        "other:namespace:qa:user:query": "other app",
        "checkpoint:keep": "session",
    }
    r.data.update(preserved)
    assert C.clear_caches() == 3
    assert r.data == preserved
