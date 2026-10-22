"""Redis 精确缓存及共享 embedding 客户端。"""

import hashlib
import json
import logging
import threading
import time
from functools import lru_cache

import redis
from openai import OpenAI

from starforge.config import settings

logger = logging.getLogger(__name__)
_SEMANTIC_CACHE = True
_r = None
_r_lock = threading.Lock()
_retry_after = 0.0
_SCAN_COUNT = 500
SEMANTIC_PREFIX = "search:v2:"
QA_PREFIX = "qa:v2:"
QA_TTL = 3600
_embed_client = None
_embed_lock = threading.Lock()


def set_semantic_cache(enabled: bool) -> None:
    """开关问答与搜索结果缓存。"""
    global _SEMANTIC_CACHE
    _SEMANTIC_CACHE = enabled


def _get_redis():
    """获取 Redis 客户端，连接失败后短暂冷却再尝试。"""
    global _r, _retry_after
    if _r:
        return _r
    if time.monotonic() < _retry_after:
        return None
    with _r_lock:
        if _r:
            return _r
        if time.monotonic() < _retry_after:
            return None
        try:
            client = redis.Redis.from_url(
                settings.redis_url, socket_timeout=1, socket_connect_timeout=1,
                decode_responses=True,
            )
            client.ping()
            _r = client
        except Exception as exc:
            logger.warning("Redis 不可用，缓存降级：%s", exc)
            _retry_after = time.monotonic() + 30
            _r = None
    return _r


def _redis_failed(client) -> None:
    """连接运行中失败时也进入冷却，避免每个缓存操作重复超时。"""
    global _r, _retry_after
    if client is None:
        return
    with _r_lock:
        if _r is client:
            _r = None
            _retry_after = time.monotonic() + 30
            try:
                client.close()
            except Exception:
                pass


def cache_get(key: str):
    """读取 JSON 缓存，故障或未命中返回 None。"""
    r = None
    try:
        r = _get_redis()
        raw = r.get(key) if r is not None else None
    except Exception:
        _redis_failed(r)
        return None
    try:
        return json.loads(raw) if raw is not None else None
    except (ValueError, TypeError):
        return None


def cache_set(key: str, value, ttl: int) -> None:
    """写入带有效期的 JSON 缓存，故障时忽略。"""
    r = None
    try:
        r = _get_redis()
        if r is not None:
            r.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)
    except Exception:
        _redis_failed(r)


def close_clients() -> None:
    """关闭缓存和向量客户端并重置进程缓存。"""
    global _r, _embed_client, _retry_after
    with _r_lock, _embed_lock:
        for client in (_r, _embed_client):
            if client and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    logger.warning("关闭缓存客户端失败")
        _r = None
        _embed_client = None
        _retry_after = 0.0
        _embed_cached.cache_clear()


def _key_hash(s: str) -> str:
    """生成稳定的缓存键摘要。"""
    return hashlib.sha256(s.encode()).hexdigest()


def _get_embed_client() -> OpenAI:
    """懒加载具有有限超时的 embedding 客户端。"""
    global _embed_client
    if _embed_client is None:
        with _embed_lock:
            if _embed_client is None:
                _embed_client = OpenAI(
                    api_key=settings.embedding_api_key, base_url=settings.embedding_base_url,
                    timeout=5.0, max_retries=0,
                )
    return _embed_client


@lru_cache(maxsize=512)
def _embed_cached(query: str) -> tuple[float, ...]:
    """在进程内缓存同一查询的 embedding。"""
    resp = _get_embed_client().embeddings.create(model=settings.embedding_model, input=query)
    return tuple(resp.data[0].embedding)


def _embed(query: str) -> list[float]:
    """返回查询的 embedding 向量。"""
    return list(_embed_cached(query))


def semantic_get_stats(query: str, threshold: float = 0.7) -> tuple[str | None, dict]:
    """兼容原接口的精确搜索缓存，不扫描其他查询或计算向量。"""
    data = cache_get(SEMANTIC_PREFIX + _key_hash(query)) if _SEMANTIC_CACHE else None
    result = data.get("result") if isinstance(data, dict) and data.get("query") == query else None
    hit = result is not None
    return result, {"candidates": int(hit), "best": 1.0 if hit else None,
                    "threshold": threshold, "hit": hit, "embed_fail": False,
                    "nearest": query if hit else None}


def semantic_get(query: str, threshold: float = 0.7):
    """按原始查询精确读取搜索缓存。"""
    return semantic_get_stats(query, threshold)[0]


def semantic_set(query: str, result: str, ttl: int) -> None:
    """缓存同一查询的搜索结果。"""
    if _SEMANTIC_CACHE:
        cache_set(SEMANTIC_PREFIX + _key_hash(query), {"result": result, "query": query}, ttl)


def qa_set(user_id: str, query: str, memory_text: str, old_memory: str = "",
           old_topic: str = "", topics: list | None = None, *, score: float = 0.0) -> None:
    """缓存同一用户与查询的记忆片段及真实检索分数。"""
    if _SEMANTIC_CACHE:
        cache_set(f"{QA_PREFIX}{user_id}:{_key_hash(query)}", {
            "memory_text": memory_text, "old_memory": old_memory, "old_topic": old_topic,
            "topics": topics or [], "score": score,
        }, QA_TTL)


def invalidate_qa_for_topic(topic: str) -> None:
    """变更记忆后清理依赖主题的问答缓存和短期检索缓存。"""
    if not topic:
        return
    try:
        r = _get_redis()
        if r is None:
            return
        for pattern in (f"{QA_PREFIX}*", "mem:*"):
            for key in r.scan_iter(pattern, count=_SCAN_COUNT):
                data = cache_get(key)
                if pattern == "mem:*" or (isinstance(data, dict) and
                        (topic in data.get("topics", []) or data.get("old_topic") == topic)):
                    r.delete(key)
    except Exception:
        logger.warning("记忆缓存失效失败", exc_info=True)


def qa_get(user_id: str, query: str, threshold: float = 0.7) -> dict | None:
    """精确读取问答缓存，不将相似问题当成相同问题。"""
    if not _SEMANTIC_CACHE:
        return None
    data = cache_get(f"{QA_PREFIX}{user_id}:{_key_hash(query)}")
    return data if isinstance(data, dict) else None
