"""QA 的单文档一致性、作用域和失效契约。"""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
from pymilvus import MilvusClient
from pymilvus.client.grpc_handler import GrpcHandler
from pymilvus.grpc_gen.common_pb2 import ConsistencyLevel
from starforge.core import cache as C
from starforge.config import settings
from starforge.orchestration import multiagent as MA
from starforge.sources import memory as M
from starforge.sources import retrieval as R


@pytest.fixture
def memory_node(redis_cache, monkeypatch, tmp_path):
    """真实检索与删除流程，使用临时 SQLite 和合成的召回结果。"""
    rows = [{"id": "r1", "text": "合成旧条目", "topic": "合成主题",
             "created_at": None, "metadata": {"sources": ["https://example.invalid/1"]},
             "cosine": 0.9, "sparse_rank": None, "rank_score": 0.03}]

    def delete(*args):
        count = len(rows)
        rows.clear()
        return count

    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(M, "hybrid_recall", lambda *a, **k: list(rows))
    monkeypatch.setattr(M.store, "get_client", lambda: SimpleNamespace(has_collection=lambda _: True))
    monkeypatch.setattr(M.store, "delete_by_expr", delete)

    def load(request="合成问题"):
        state = MA.AgentState(request=request, user_id="u")
        return MA.load_memory_node(state)["memory_text"]

    return load


@pytest.mark.parametrize("request_text", ["合成问题", "相似问法"])
def test_qa_misses_on_first_request_after_redis_recovers(
    memory_node, redis_cache, monkeypatch, request_text,
):
    r, _ = redis_cache
    assert memory_node() == "- 合成旧条目"
    with monkeypatch.context() as offline:
        offline.setattr(C, "_get_redis", lambda: None)
        assert M.delete_research("合成主题") == 1
    assert M.memory_generation() == 1
    assert any(key.startswith(C._prefix() + "qa:") for key in r.data)
    assert memory_node(request_text) == ""


def test_slow_retrieval_cannot_refill_qa_after_delete(memory_node, monkeypatch):
    started, release = Event(), Event()
    recall = M.hybrid_recall

    def delayed_recall(*args, **kwargs):
        snapshot = recall(*args, **kwargs)
        if snapshot:
            started.set()
            assert release.wait(timeout=5)
        return snapshot

    monkeypatch.setattr(M, "hybrid_recall", delayed_recall)
    with ThreadPoolExecutor(max_workers=1) as pool:
        delayed = pool.submit(memory_node)
        try:
            assert started.wait(timeout=5)
            assert M.delete_research("合成主题") == 1
        finally:
            release.set()
        delayed.result(timeout=5)

    assert memory_node() == ""
    assert memory_node("相似问法") == ""


def test_qa_write_overlapping_delete_cannot_overwrite_fresh_entry(
    memory_node, redis_cache, monkeypatch,
):
    r, _ = redis_cache
    write = r.eval
    fresh = {**M.hybrid_recall()[0], "topic": "新主题", "text": "合成新条目"}

    def write_after_delete(script, numkeys, key, *args):
        if key.startswith(C._prefix() + "qa:"):
            monkeypatch.setattr(r, "eval", write)
            assert M.delete_research("合成主题") == 1
            monkeypatch.setattr(M, "hybrid_recall", lambda *a, **k: [fresh])
            assert memory_node() == "- 合成新条目"
        return write(script, numkeys, key, *args)

    monkeypatch.setattr(r, "eval", write_after_delete)
    memory_node()

    assert memory_node() == "- 合成新条目"
    assert memory_node("相似问法") == "- 合成新条目"


@pytest.mark.parametrize("request_text", ["合成问题", "相似问法"])
@pytest.mark.parametrize("revision_suffix", ["", "_0"], ids=["legacy", "bounded"])
def test_qa_rejects_legacy_records_at_initial_revision(
    memory_node, redis_cache, monkeypatch, request_text, revision_suffix,
):
    r, _ = redis_cache
    monkeypatch.setattr(M, "hybrid_recall", lambda *a, **k: [])
    assert M.memory_generation() == 0
    old_scope = C._key_hash("u") + revision_suffix
    old_key = f"{C._prefix()}qa:{old_scope}:{C._key_hash('合成问题')}"
    r.data[old_key] = {
        "kind": "qa", "scope": old_scope, "has_vector": "1",
        "emb": C._vector("合成问题"), "topics": C._key_hash("合成主题"),
        "body": json.dumps({"query": "合成问题", "memory_text": "旧版缓存正文",
                            "old_memory": "", "old_topic": "", "topics": ["合成主题"]}),
    }

    assert memory_node(request_text) == ""


def test_qa_cannot_refill_from_old_bounded_retrieval_cache(memory_node):
    assert M.delete_research("合成主题") == 1
    old_key = f"mem:{M.COLLECTION}:1:0:u:合成问题:10:False:0.75"
    C.cache_set(old_key, [{
        "entity": {"topic": "合成主题", "text": "已删除的合成条目", "sources": [],
                   "semantic_score": 0.9}, "score": 0.9, "rank_score": 0.03,
    }], ttl=60)

    assert memory_node() == ""


@pytest.mark.parametrize("hybrid", [True, False], ids=["hybrid", "bm25-fallback"])
def test_post_delete_recall_caches_only_visible_rows(redis_cache, monkeypatch, tmp_path, hybrid):
    # 模拟已有的 Bounded 集合：删除确认后，旧副本仍可返回被删条目。
    # 保留真正的 PyMilvus 请求构造，仅替换 RPC 和搜索响应解包后的数据。
    source = "https://example.invalid/synthetic"
    kept = {"id": "keep", "distance": 0.9, "entity": {"text": "合成保留条目",
            "metadata": {"topic": "保留主题", "sources": [source]}}}
    removed = {"id": "delete", "distance": 0.95, "entity": {"text": "合成删除条目",
               "metadata": {"topic": "合成主题", "sources": [source]}}}
    requests = []
    deleted = replica_current = False

    def delete(*, collection_name, expression, **kwargs):
        nonlocal deleted
        assert collection_name == M.COLLECTION and expression == 'metadata["topic"] == "合成主题"'
        deleted = True
        return SimpleNamespace(primary_keys=[], delete_count=1, cost=0)

    def execute(request, *_args, **_kwargs):
        requests.append(request)
        strong = (not request.use_default_consistency
                  and request.consistency_level == ConsistencyLevel.Strong
                  and request.guarantee_timestamp == 0)
        return [[kept]] if deleted and (strong or replica_current) else [[removed, kept]]

    def embed(_query):
        if not hybrid:
            raise RuntimeError("synthetic embedding unavailable")
        return [0.1] * 4

    handler = object.__new__(GrpcHandler)
    handler.has_collection = lambda name, **kwargs: name == M.COLLECTION
    handler.delete = delete
    handler._execute_search = handler._execute_hybrid_search = execute
    client = object.__new__(MilvusClient)
    client._get_connection = lambda: handler
    monkeypatch.setattr(R, "_embed", embed)
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(M.store, "get_client", lambda: client)

    assert M.delete_research("合成主题") == 1
    assert M.memory_generation() == 1
    query = "合成问题"
    first = MA.load_memory_node(MA.AgentState(request=query, user_id="u"))["memory_text"]
    replica_current = True
    hits = M.search_research(query, user_id="u")
    exact = MA.load_memory_node(MA.AgentState(request=query, user_id="u"))["memory_text"]
    similar = MA.load_memory_node(MA.AgentState(request="相似问法", user_id="u"))["memory_text"]

    assert [hit["entity"]["text"] for hit in hits] == ["合成保留条目"]
    assert (first, exact, similar) == ("- 合成保留条目",) * 3
    assert len(requests) == (2 if hybrid else 1)
    all_requests = [req for request in requests for req in (request, *getattr(request, "requests", ()))]
    assert all(not req.use_default_consistency and req.consistency_level == ConsistencyLevel.Strong
               and req.guarantee_timestamp == 0 for req in all_requests)


@pytest.mark.parametrize("request_text", ["合成问题", "相似问法"])
def test_qa_is_skipped_when_deletion_revision_is_unavailable(
    memory_node, monkeypatch, tmp_path, request_text,
):
    assert memory_node() == "- 合成旧条目"
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "missing" / "memory.db")

    assert memory_node(request_text) == ""


def test_retrieval_started_without_revision_does_not_write_qa(memory_node, monkeypatch):
    generations = M._generations
    available = False

    def read_generations():
        if not available:
            raise sqlite3.OperationalError("database is locked")
        return generations()

    def search(*args, **kwargs):
        nonlocal available
        if available:
            return []
        available = True
        return [{"entity": {"topic": "合成主题", "text": "合成回退条目", "sources": [],
                            "semantic_score": 0.9}, "score": 0.9, "rank_score": 0.03}]

    monkeypatch.setattr(M, "_generations", read_generations)
    monkeypatch.setattr(MA, "search_research", search)
    assert memory_node() == "- 合成回退条目"
    assert M.memory_generation() == 0
    assert memory_node("相似问法") == ""


def test_qa_rechecks_revision_if_cache_read_overlaps_delete(memory_node, redis_cache, monkeypatch):
    r, _ = redis_cache
    assert memory_node() == "- 合成旧条目"
    hget = r.hget

    def read_and_delete(key, field):
        raw = hget(key, field)
        if raw is not None and field == "body" and key.startswith(C._prefix() + "qa:"):
            assert M.delete_research("合成主题") == 1
        return raw

    monkeypatch.setattr(r, "hget", read_and_delete)
    assert memory_node() == ""


def test_qa_has_one_authoritative_document(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题", "长" * 2000, old_topic="旧主题", topics=["主题"], deletion_revision=0)
    assert len(r.data) == 1
    row = next(iter(r.data.values()))
    assert "ref" not in row
    assert C.json.loads(row["body"])["memory_text"] == "长" * 2000
    assert len(row["emb"]) == settings.cache_vector_dimensions * 4
    assert len(r.expires) == 1


def test_qa_semantic_lookup_is_scoped_to_user(redis_cache):
    C.qa_set("u1", "原问题", "自己的记忆", deletion_revision=0)
    C.qa_set("u2", "另一个问题", "别人的记忆", deletion_revision=0)
    assert C.qa_get("u1", "新问法", deletion_revision=0)["memory_text"] == "自己的记忆"
    assert C.qa_get("u3", "原问题", deletion_revision=0) is None


def test_search_cache_is_also_scoped(redis_cache):
    C.semantic_set("原问题", "甲的结果", 60, scope="甲")
    assert C.semantic_get("新问法", scope="甲") == "甲的结果"
    assert C.semantic_get("原问题", scope="乙") is None


def test_qa_respects_semantic_threshold(redis_cache, monkeypatch):
    C.qa_set("u", "原问题", "正文", deletion_revision=0)
    monkeypatch.setattr(C, "_embed", lambda q: [0.0, 1.0, 0.0])
    assert C.qa_get("u", "无关问题", 0.7, deletion_revision=0) is None
    assert C.qa_get("u", "无关问题", 0.0, deletion_revision=0)["sim"] == pytest.approx(0.0)


def test_invalidation_deletes_body_and_vector_together(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题一", "失效的正文", topics=["木星,大红斑"], deletion_revision=0)
    C.qa_set("u", "问题二", "保留的正文", old_topic="土星", deletion_revision=0)
    C.invalidate_qa_for_topic("木星,大红斑")
    assert len(r.data) == 1
    assert C.qa_get("u", "问题一", deletion_revision=0)["memory_text"] == "保留的正文"
    C.invalidate_qa_for_topic("土星")
    assert r.data == {}
    assert C.qa_get("u", "问题一", deletion_revision=0) is None


def test_invalidation_falls_back_to_bounded_maintenance(redis_cache, monkeypatch):
    r, _ = redis_cache
    for n in range(140):
        C.qa_set("u", f"问题{n}", "正文", topics=["主题"], deletion_revision=0)
    monkeypatch.setattr(C, "_get_index", lambda: None)
    C.invalidate_qa_for_topic("主题")
    assert not r.data
    assert max(r.batches) <= C._BATCH_SIZE
    assert all(call[2] == C._SCAN_COUNT for call in r.calls if call[0] == "scan")


def test_embedding_failure_replaces_old_vector_atomically(redis_cache, monkeypatch):
    r, _ = redis_cache
    C.qa_set("u", "问题", "旧正文", deletion_revision=0)
    def fail(_):
        raise RuntimeError("embedding down")
    monkeypatch.setattr(C, "_embed", fail)
    C.qa_set("u", "问题", "新正文", deletion_revision=0)
    row = next(iter(r.data.values()))
    assert row["has_vector"] == "0" and "emb" not in row
    assert C.qa_get("u", "问题", deletion_revision=0)["memory_text"] == "新正文"
    assert C.qa_get("u", "类似问题", deletion_revision=0) is None


def test_changed_model_or_policy_cannot_hit_old_cache(redis_cache, monkeypatch):
    C.qa_set("u", "问题", "正文", deletion_revision=0)
    monkeypatch.setattr(settings, "redis_cache_version", "next")
    assert C.qa_get("u", "问题", deletion_revision=0) is None


def test_clearing_cache_includes_old_vectors_and_preserves_sessions(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题", "正文", deletion_revision=0)
    r.data.update({"qa:old": "x", "qavec:old": {}, "semantic:old": "x",
                   "mem:old": "x", "checkpoint:keep": "session"})
    assert C.clear_caches() == 5
    assert r.data == {"checkpoint:keep": "session"}


def test_clearing_cache_preserves_coordination_keys_and_other_namespaces(redis_cache):
    r, _ = redis_cache
    C.qa_set("u", "问题", "记忆", deletion_revision=0)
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
