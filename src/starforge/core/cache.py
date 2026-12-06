"""可选 Redis 缓存：确定键直读、单文档向量检索与有界维护。"""
import hashlib
import json
import logging
import math
import threading
import time
from functools import lru_cache
from itertools import islice

from langchain.embeddings import init_embeddings

from starforge.config import settings
from starforge.core.execution_policy import is_evaluating
from starforge.core.cache_metrics import observe, snapshot as metrics_snapshot
from starforge.core.redis_runtime import cache_error, get_cache_redis as _get_redis, shared_instance
from starforge.middleware.logger import traceable

logger = logging.getLogger(__name__)
_SEMANTIC_CACHE = True
_SCAN_COUNT = 500
_BATCH_SIZE = 128
QA_TTL = 86400 * 7
PAGE_PREFIX = "page:"
PAGE_TTL = 3600

# 单键原子更新正文、元数据、向量与 TTL。调用前校验参数，避免脚本中途类型错误。
_WRITE_RECORD = """
redis.call('HSET', KEYS[1], unpack(ARGV, 2))
if redis.call('HGET', KEYS[1], 'has_vector') == '0' then
    redis.call('HDEL', KEYS[1], 'emb')
end
redis.call('EXPIRE', KEYS[1], ARGV[1])
return 1
"""
_WRITE_PAGE = """
local old = redis.call('GET', KEYS[1])
if old and ARGV[3] == 'search' then
    local ok, data = pcall(cjson.decode, old)
    if ok and type(data) == 'table' and data.source == 'fetch' then return 0 end
end
redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[1])
return 1
"""


def set_semantic_cache(enabled: bool) -> None:
    global _SEMANTIC_CACHE
    _SEMANTIC_CACHE = enabled


def semantic_cache_enabled() -> bool:
    return _SEMANTIC_CACHE and not is_evaluating()


def _key_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fingerprint() -> str:
    identity = [settings.embedding_model, settings.embedding_base_url,
                settings.cache_vector_dimensions, settings.redis_cache_version]
    return _key_hash(json.dumps(identity))[:20]


def _prefix() -> str:
    return f"{settings.redis_cache_namespace}:{_fingerprint()}:"


def _scope_tag(scope: str, deletion_revision: int | None = None) -> str:
    scope_hash = _key_hash(scope)
    if deletion_revision is None:
        return scope_hash
    # 旧 QA 缺少源分数，且正文可能含已过期的搜索资料。复用现有 scope TAG 索引，按格式和删除版本隔离。
    return f"{scope_hash}_strong_evidence_{deletion_revision}"


def _record_key(kind: str, scope: str, query: str, *, deletion_revision: int | None = None) -> str:
    return f"{_prefix()}{kind}:{_scope_tag(scope, deletion_revision)}:{_key_hash(query)}"


def cache_get(key: str):
    with observe("value", "get") as event:
        r = _get_redis()
        if r is None:
            event["outcome"] = "unavailable"
            return None
        try:
            raw = r.get(key)
            if raw is None:
                return None
            data = json.loads(raw)
            event.update(outcome="exact_hit", bytes=len(raw.encode("utf-8")))
            return data
        except Exception as exc:
            event["outcome"] = "error"
            cache_error(exc)
            return None


def cache_set(key: str, value, ttl: int) -> None:
    with observe("value", "set") as event:
        r = _get_redis()
        if r is None:
            event["outcome"] = "unavailable"
            return
        try:
            if ttl <= 0:
                return
            raw = json.dumps(value, ensure_ascii=False)
            r.set(key, raw, ex=int(ttl))
            event.update(outcome="write", bytes=len(raw.encode("utf-8")))
        except Exception as exc:
            event["outcome"] = "error"
            cache_error(exc)


_embed_model = None
_embed_lock = threading.Lock()


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        with _embed_lock:
            if _embed_model is None:
                _embed_model = init_embeddings(
                    settings.embedding_model, provider="openai",
                    api_key=settings.embedding_api_key,
                    base_url=settings.embedding_base_url,
                    check_embedding_ctx_length=False,
                )
    return _embed_model


@lru_cache(maxsize=512)
def _embed_cached(query: str, model_version: str = "") -> tuple[float, ...]:
    return tuple(_get_embed_model().embed_query(query))


def _embed(query: str) -> list[float]:
    with observe("embedding", "get") as event:
        before = _embed_cached.cache_info().hits
        result = list(_embed_cached(query, _fingerprint()))
        event["outcome"] = "exact_hit" if _embed_cached.cache_info().hits > before else "computed"
        return result


_index_state: dict = {"identity": None, "index": None, "retry_at": 0.0}
_index_lock = threading.Lock()


def _index_failed(exc: Exception) -> None:
    with _index_lock:
        _index_state.update(index=None, retry_at=time.monotonic() + settings.redis_retry_cooldown)
    cache_error(exc)


def _get_index():
    """暂时停用失败的相似检索，保留精确缓存；冷却后重新探测。"""
    identity = _prefix()
    st = _index_state
    if st["identity"] == identity:
        if st["index"] is not None:
            return st["index"]
        if time.monotonic() < st["retry_at"]:
            return None
    with _index_lock:
        if st["identity"] == identity:
            if st["index"] is not None:
                return st["index"]
            if time.monotonic() < st["retry_at"]:
                return None
        r = _get_redis()
        if r is None:
            return None
        try:
            from redisvl.index import SearchIndex
            from redisvl.schema import IndexSchema

            schema = IndexSchema.from_dict({
                "index": {"name": "starforge_cache_" + _key_hash(identity)[:20],
                          "prefix": identity, "storage_type": "hash"},
                "fields": [{"name": name, "type": "tag"}
                           for name in ("kind", "scope", "topics", "has_vector")]
                + [{"name": "emb", "type": "vector", "attrs": {
                    "dims": settings.cache_vector_dimensions, "algorithm": "flat",
                    "datatype": "float32", "distance_metric": "cosine",
                }}],
            })
            idx = SearchIndex(schema, redis_client=r)
            idx.create(overwrite=False)
            st.update(identity=identity, index=idx, retry_at=0.0)
            return idx
        except Exception as exc:
            st.update(identity=identity, index=None,
                      retry_at=time.monotonic() + settings.redis_retry_cooldown)
            logger.warning("缓存索引暂不可用，保留精确缓存（%s）", type(exc).__name__)
            cache_error(exc)
            return None


def _vector(query: str) -> bytes:
    import numpy as np
    emb = np.asarray(_embed(query), dtype="float32")
    if emb.shape != (settings.cache_vector_dimensions,) or not np.isfinite(emb).all():
        raise ValueError("invalid cache embedding")
    if not np.any(emb):
        raise ValueError("zero cache embedding")
    return emb.tobytes()


def _write(kind: str, scope: str, query: str, payload: dict, ttl: int, *,
           deletion_revision: int | None = None) -> None:
    if not semantic_cache_enabled() or ttl <= 0:
        return
    with observe(kind, "set") as event:
        r = _get_redis()
        if r is None:
            event["outcome"] = "unavailable"
            return
        try:
            raw = json.dumps({**payload, "query": query}, ensure_ascii=False)
            topics = {t for t in payload.get("topics", []) if isinstance(t, str)}
            if payload.get("old_topic"):
                topics.add(payload["old_topic"])
            fields = {"kind": kind, "scope": _scope_tag(scope, deletion_revision), "body": raw,
                      "topics": ",".join(sorted(_key_hash(t) for t in topics))}
            try:
                fields.update(emb=_vector(query), has_vector="1")
            except Exception:
                # embedding 故障仍保存精确结果；原子移除旧向量，避免语义错配。
                fields["has_vector"] = "0"
                event["embed_fail"] = True
            args = [item for pair in fields.items() for item in pair]
            key = _record_key(kind, scope, query, deletion_revision=deletion_revision)
            r.eval(_WRITE_RECORD, 1, key, int(ttl), *args)
            event.update(outcome="write", bytes=len(raw.encode("utf-8")))
        except Exception as exc:
            event["outcome"] = "error"
            cache_error(exc)


def _payload(raw, kind: str) -> dict | None:
    try:
        data = json.loads(raw)
        field = "memory_text" if kind == "qa" else "result"
        return data if isinstance(data, dict) and isinstance(data.get(field), str) else None
    except (TypeError, ValueError):
        return None


def _lookup(kind: str, scope: str, query: str, threshold: float, *,
            deletion_revision: int | None = None):
    stats = {"candidates": 0, "best": None, "threshold": threshold,
             "hit": False, "embed_fail": False, "mode": "miss"}
    if not semantic_cache_enabled():
        stats["mode"] = "disabled"
        return None, stats
    with observe(kind, "get") as event:
        r = _get_redis()
        if r is None:
            stats["mode"] = event["outcome"] = "unavailable"
            return None, stats
        try:
            key = _record_key(kind, scope, query, deletion_revision=deletion_revision)
            raw = r.hget(key, "body")
            data = _payload(raw, kind)
            if data is not None:
                stats.update(candidates=1, best=1.0, hit=True,
                             nearest=data.get("query", "?"), mode="exact_hit")
                event.update(outcome="exact_hit", bytes=len(raw.encode("utf-8")))
                return data, stats
            idx = _get_index()
            if idx is None:
                stats["mode"] = event["outcome"] = "index_unavailable"
                return None, stats
            from redisvl.query import CountQuery, VectorQuery
            from redisvl.query.filter import Tag
            filters = ((Tag("kind") == kind) & (Tag("scope") == _scope_tag(scope, deletion_revision))
                       & (Tag("has_vector") == "1"))
            stats["candidates"] = int(idx.query(CountQuery(filters)))
            if not stats["candidates"]:
                return None, stats
            try:
                vector = _vector(query)
            except Exception:
                stats.update(embed_fail=True, mode="embed_error")
                event["outcome"] = "embed_error"
                return None, stats
            hits = idx.query(VectorQuery(
                vector=vector, vector_field_name="emb", dtype="float32",
                return_fields=["body"], filter_expression=filters,
                return_score=True, num_results=3,
            ))
            event["bytes"] = sum(len((h.get("body") or "").encode("utf-8")) for h in hits)
            for hit in hits:
                data = _payload(hit.get("body"), kind)
                sim = 1.0 - float(hit.get("vector_distance", "nan"))
                if data is None or not math.isfinite(sim):
                    continue
                sim = max(-1.0, min(1.0, sim))
                stats.update(best=sim, nearest=data.get("query", "?"))
                if sim >= threshold:
                    stats.update(hit=True, mode="semantic_hit")
                    event["outcome"] = "semantic_hit"
                    return data, stats
                break
            return None, stats
        except Exception as exc:
            stats["mode"] = event["outcome"] = "error"
            _index_failed(exc)
            return None, stats


@traceable("cache.qa", run_type="retriever")
def qa_get(user_id: str, query: str, threshold: float = 0.7, *,
           deletion_revision: int | None) -> dict | None:
    if deletion_revision is None:
        return None
    data, stats = _lookup("qa", user_id, query, threshold, deletion_revision=deletion_revision)
    return {**data, "sim": stats["best"]} if data is not None else None


def qa_set(user_id: str, query: str, memory_text: str, old_memory: str = "",
           old_topic: str = "", topics: list | None = None, *,
           deletion_revision: int | None, memory_score: float = 0.0,
           memory_hits: int = 0) -> None:
    if deletion_revision is None:
        return
    payload = {"memory_text": memory_text, "old_memory": old_memory,
               "old_topic": old_topic, "topics": topics or [],
               "memory_score": memory_score, "memory_hits": memory_hits}
    _write("qa", user_id, query, payload, QA_TTL, deletion_revision=deletion_revision)


@traceable("cache.semantic", run_type="retriever")
def semantic_get_stats(query: str, threshold: float = 0.7, *, scope: str | None = None):
    data, stats = _lookup("semantic", settings.user_id if scope is None else scope, query, threshold)
    return (data["result"] if data is not None else None), stats


def semantic_get(query: str, threshold: float = 0.7, *, scope: str | None = None):
    return semantic_get_stats(query, threshold, scope=scope)[0]


def semantic_set(query: str, result: str, ttl: int, *, scope: str | None = None) -> None:
    _write("semantic", settings.user_id if scope is None else scope, query, {"result": result}, ttl)


def page_get(url: str) -> dict | None:
    return cache_get(PAGE_PREFIX + _key_hash(url)) if url else None


def page_set_many(pages, ttl: int = PAGE_TTL) -> None:
    """批量保存页面；已有抓取全文不会被搜索节选覆盖。"""
    if ttl <= 0:
        return
    with observe("page", "set") as event:
        r = _get_redis()
        if r is None:
            event["outcome"] = "unavailable"
            return
        try:
            count = 0
            for batch in _batches(pages):
                pipe = r.pipeline(transaction=False)
                for url, text, source in batch:
                    if not url or not text or source not in ("fetch", "search"):
                        continue
                    raw = json.dumps({"url": url, "text": text, "source": source,
                                      "chars": len(text)}, ensure_ascii=False)
                    pipe.eval(_WRITE_PAGE, 1, PAGE_PREFIX + _key_hash(url), int(ttl), raw, source)
                    event["bytes"] += len(raw.encode("utf-8"))
                    count += 1
                pipe.execute()
            event.update(outcome="write", records=count)
        except Exception as exc:
            event["outcome"] = "error"
            cache_error(exc)


def page_set(url: str, text: str, source: str, ttl: int = PAGE_TTL) -> None:
    if url and text:
        page_set_many([(url, text, source)], ttl)


def _batches(items):
    it = iter(items)
    while batch := list(islice(it, _BATCH_SIZE)):
        yield batch


def invalidate_qa_for_topic(topic: str) -> None:
    """按 TAG 删除权威文档；索引不可用时只在维护路径分批扫描。"""
    if not topic:
        return
    with observe("qa", "invalidate") as event:
        r = _get_redis()
        if r is None:
            event["outcome"] = "unavailable"
            return
        deleted = 0
        tag = _key_hash(topic)
        try:
            idx = _get_index()
            if idx is not None:
                try:
                    from redisvl.query import FilterQuery
                    from redisvl.query.filter import Tag
                    query = FilterQuery((Tag("kind") == "qa") & (Tag("topics") == tag),
                                        return_fields=["id"], num_results=_BATCH_SIZE)
                    while hits := idx.query(query):
                        removed = r.unlink(*(h["id"] for h in hits))
                        deleted += removed
                        if not removed:
                            break
                    event.update(outcome="invalidated", records=deleted)
                    return
                except Exception as exc:
                    _index_failed(exc)
            event["fallback"] = True
            for keys in _batches(r.scan_iter(_prefix() + "qa:*", count=_SCAN_COUNT)):
                pipe = r.pipeline(transaction=False)
                for key in keys:
                    pipe.hget(key, "topics")
                matches = [key for key, topics in zip(keys, pipe.execute())
                           if tag in (topics or "").split(",")]
                if matches:
                    deleted += r.unlink(*matches)
            event.update(outcome="invalidated", records=deleted)
        except Exception as exc:
            event["outcome"] = "error"
            cache_error(exc)


def clear_caches() -> int:
    """评测维护：分批清当前缓存和旧双写缓存，保留所有会话检查点。"""
    r = _get_redis()
    if r is None:
        return 0
    deleted = 0
    # 仅清内容文档。namespace 下还有 lease:search:* / lease:asks，活跃租约不能删。
    namespace = settings.redis_cache_namespace
    patterns = (f"{namespace}:*:qa:*", f"{namespace}:*:semantic:*",
                "qa:*", "qavec:*", "semantic:*", "mem:*")
    for pattern in patterns:
        for keys in _batches(r.scan_iter(pattern, count=_SCAN_COUNT)):
            deleted += r.unlink(*keys)
    return deleted


def warn_if_eviction_unsafe() -> None:
    r = _get_redis()
    if r is None:
        return
    try:
        policy = str(r.config_get("maxmemory-policy").get("maxmemory-policy", ""))
        maxmem = int(r.config_get("maxmemory").get("maxmemory", 0))
        if not maxmem:
            logger.warning("Redis 缓存未设置 maxmemory，内存增长没有上限")
        elif policy == "noeviction":
            logger.warning("Redis 缓存使用 noeviction，达到 %.0fMiB 后写入会失败", maxmem / 1048576)
        if shared_instance() and policy != "noeviction":
            logger.warning("Redis 缓存与会话共享实例，%s 也可能淘汰带 TTL 的会话；"
                           "需要可靠保留会话时请分别配置 REDIS_CACHE_URL 与 REDIS_CHECKPOINT_URL", policy)
    except Exception as exc:
        logger.debug("Redis 配置自检不可用（%s）", type(exc).__name__)


def diagnostics() -> dict:
    result = {"metrics": metrics_snapshot(), "shared_with_checkpoints": shared_instance()}
    r = _get_redis()
    if r is None:
        return {**result, "redis": {"available": False}}
    try:
        pipe = r.pipeline(transaction=False)
        for section in ("memory", "persistence", "stats"):
            pipe.info(section)
        memory, persistence, stats = pipe.execute()
        result["redis"] = {"available": True, **{
            name: source.get(name) for source, names in (
                (memory, ("used_memory", "maxmemory", "maxmemory_policy")),
                (persistence, ("aof_enabled", "aof_last_write_status", "rdb_last_bgsave_status")),
                (stats, ("evicted_keys", "expired_keys")),
            ) for name in names
        }}
        idx = _index_state.get("index")
        if idx is not None:
            info = idx.info()
            result["index"] = {k: info.get(k) for k in
                               ("num_docs", "indexing", "hash_indexing_failures", "vector_index_sz_mb")}
    except Exception as exc:
        cache_error(exc)
        result["redis"] = {"available": False, "error": type(exc).__name__}
    return result
