"""Redis 缓存模块 —— 外部调用点的可选加速层。"""

import hashlib
import json
import logging
import math
import threading
from functools import lru_cache

import redis
from openai import OpenAI

from starforge.config import settings

logger = logging.getLogger(__name__)

_SEMANTIC_CACHE = True


def set_semantic_cache(enabled: bool) -> None:
    """开关语义缓存（L1 qa:* + L3 semantic:*，读写都关）。"""
    global _SEMANTIC_CACHE
    _SEMANTIC_CACHE = enabled


_r = None
_r_lock = threading.Lock()


def _get_redis():
    global _r
    if _r is not None:
        return _r if _r else None
    with _r_lock:
        if _r is None:
            try:
                client = redis.Redis.from_url(
                    settings.redis_url, socket_timeout=1, decode_responses=True
                )
                client.ping()
                _r = client
            except Exception as exc:
                logger.warning("Redis 不可用，缓存降级：%s", exc)
                _r = False
    return _r if _r else None


def cache_get(key: str):
    """读缓存（JSON 反序列化）。miss 或 Redis 不可用时返回 None。"""
    r = _get_redis()
    if r is None:
        return None
    try:
        raw = r.get(key)
        return json.loads(raw) if raw is not None else None
    except Exception:
        return None


def cache_set(key: str, value, ttl: int) -> None:
    """写缓存（JSON 序列化）。Redis 不可用或失败时静默忽略。"""
    r = _get_redis()
    if r is None:
        return
    try:
        r.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)
    except Exception:
        pass


def _key_hash(s: str) -> str:
    """生成稳定的缓存 key 哈希。"""
    return hashlib.md5(s.encode("utf-8")).hexdigest()



SEMANTIC_PREFIX = "semantic:"

_SCAN_COUNT = 500

_embed_client = None
_embed_lock = threading.Lock()


def _get_embed_client() -> OpenAI:
    """懒加载 embedding 客户端（双检锁，线程安全）。"""
    global _embed_client
    if _embed_client is None:
        with _embed_lock:
            if _embed_client is None:
                _embed_client = OpenAI(
                    api_key=settings.embedding_api_key,
                    base_url=settings.embedding_base_url,
                )
    return _embed_client


@lru_cache(maxsize=512)
def _embed_cached(query: str) -> tuple[float, ...]:
    """带进程内记忆化的 embedding。"""
    resp = _get_embed_client().embeddings.create(model=settings.embedding_model, input=query)
    return tuple(resp.data[0].embedding)


def _embed(query: str) -> list[float]:
    """调阿里 DashScope 生成 query 的 embedding 向量（与记忆系统同一模型）。"""
    return list(_embed_cached(query))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def semantic_get_stats(query: str, threshold: float = 0.7) -> tuple[str | None, dict]:
    """语义缓存检索（带命中遥测）。返回 (结果或 None, 统计)。"""
    if not _SEMANTIC_CACHE:
        return None, {"candidates": 0, "best": None, "threshold": threshold,
                      "hit": False, "embed_fail": False}
    r = _get_redis()
    if r is None:
        return None, {"candidates": 0, "best": None, "threshold": threshold,
                      "hit": False, "embed_fail": False}
    entries = []
    for key in r.scan_iter(f"{SEMANTIC_PREFIX}*", count=_SCAN_COUNT):
        try:
            entries.append(json.loads(r.get(key)))
        except Exception:
            continue
    if not entries:
        return None, {"candidates": 0, "best": None, "threshold": threshold,
                      "hit": False, "embed_fail": False}
    try:
        emb = _embed(query)
    except Exception:
        return None, {"candidates": len(entries), "best": None,
                      "threshold": threshold, "hit": False, "embed_fail": True}
    best, best_sim, nearest_query = None, -1.0, None
    for data in entries:
        try:
            sim = _cosine(emb, data["emb"])
        except Exception:
            continue
        if sim > best_sim:
            best_sim, best = sim, data["result"]
            nearest_query = str(data.get("query") or "?")
    hit = best_sim > threshold
    stats = {"candidates": len(entries),
             "best": (best_sim if best is not None else None),
             "threshold": threshold, "hit": hit, "embed_fail": False,
             "nearest": nearest_query}
    return (best if hit else None), stats


def semantic_get(query: str, threshold: float = 0.7):
    """语义缓存检索：返回与 query 最相似（余弦 > threshold）的缓存结果。"""
    return semantic_get_stats(query, threshold)[0]


def semantic_set(query: str, result: str, ttl: int) -> None:
    """写入一条语义缓存：query 的 embedding + 结果 + **原始查询词**。"""
    if not _SEMANTIC_CACHE:
        return
    r = _get_redis()
    if r is None:
        return
    try:
        emb = _embed(query)
        r.set(
            f"{SEMANTIC_PREFIX}{_key_hash(query)}",
            json.dumps({"emb": emb, "result": result, "query": query},
                       ensure_ascii=False),
            ex=ttl,
        )
    except Exception:
        pass



QA_PREFIX = "qa:"
QA_TTL = 86400 * 7


def qa_set(user_id: str, query: str, memory_text: str, old_memory: str = "", old_topic: str = "", topics: list | None = None) -> None:
    """写一条问答缓存：query 的 embedding + 记忆片段 + 最相关旧记忆 + 覆盖的主题。"""
    if not _SEMANTIC_CACHE:
        return
    r = _get_redis()
    if r is None:
        return
    try:
        emb = _embed(query)
        r.set(
            f"{QA_PREFIX}{user_id}:{_key_hash(query)}",
            json.dumps({
                "emb": emb,
                # 记下原问题：语义缓存按相似度复用，复用时要判断"这标签还准不准"
                "query": query,
                "memory_text": memory_text,
                "old_memory": old_memory,
                "old_topic": old_topic,
                "topics": topics or [],
            }, ensure_ascii=False),
            ex=QA_TTL,
        )
    except Exception:
        pass


def invalidate_qa_for_topic(topic: str) -> None:
    """按主题失效问答缓存：删掉所有依赖该主题的 qa 缓存条目。"""
    if not topic:
        return
    r = _get_redis()
    if r is None:
        return
    try:
        # scan_iter基于游标的迭代器，每次只取一小批，避免一次性拉取所有 key 导致阻塞
        for k in r.scan_iter(f"{QA_PREFIX}*", count=_SCAN_COUNT):
            try:
                d = json.loads(r.get(k))
                if topic in d.get("topics", []) or d.get("old_topic") == topic:
                    r.delete(k)
            except Exception:
                continue
    except Exception:
        pass


def qa_get(user_id: str, query: str, threshold: float = 0.7) -> dict | None:
    """问答缓存检索：返回与 query 最相似（余弦 >= threshold）的条目 dict，miss 返回 None。"""
    if not _SEMANTIC_CACHE:
        return None
    r = _get_redis()
    if r is None:
        return None
    entries = []
    for key in r.scan_iter(f"{QA_PREFIX}{user_id}:*", count=_SCAN_COUNT):
        try:
            entries.append(json.loads(r.get(key)))
        except Exception:
            continue
    if not entries:
        return None
    try:
        emb = _embed(query)
    except Exception:
        return None
    best_data, best_sim = None, threshold
    for data in entries:
        try:
            sim = _cosine(emb, data["emb"])
        except Exception:
            continue
        if sim > best_sim:
            best_sim, best_data = sim, data
    if best_data is not None:
        # 把相似度一起带回去：调用方要靠它判"这条缓存到底有多像"，
        # 以前只给内容，调用方只能猜一个分数（结果写死成了 0.8）。
        best_data = {**best_data, "sim": best_sim}
    return best_data
