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
                    settings.cache_url(), socket_timeout=1, decode_responses=True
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


# L3 语义缓存是"全量读回再逐条算余弦"，没有用户维度也没有索引 —— 条目一多，
# 每个问题都要把上一小时的搜索缓存整个搬回内存。留一条一次性告警，
# 让它在变慢之前就出现，而不是等到用户抱怨首字。
_SEMANTIC_WARN_LIMIT = 200
_SEMANTIC_WARNED = False


def _warn_semantic_growth(count: int, nbytes: int) -> None:
    global _SEMANTIC_WARNED
    if _SEMANTIC_WARNED or count < _SEMANTIC_WARN_LIMIT:
        return
    _SEMANTIC_WARNED = True
    logger.warning(
        "[cache] L3 语义缓存已 %d 条（本轮读回 %.1fMB）。它没有索引也没有用户维度，"
        "每问一次都要全量读回 + 逐条算余弦，而这段在首字之前 —— 条目再涨就要改索引了。",
        count, nbytes / 1048576,
    )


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
    keys = list(r.scan_iter(f"{SEMANTIC_PREFIX}*", count=_SCAN_COUNT))
    if not keys:
        return None, {"candidates": 0, "best": None, "threshold": threshold,
                      "hit": False, "embed_fail": False}
    # 一次 MGET 取回全部：原来是在 scan 循环里逐条 `r.get(key)`，那是 N 次往返。
    # 这段跑在**首字之前**（记忆加载与安全门并行），N 一大就直接变成首字延迟；
    # 而一条 entry 带 1024 维向量 + 正文，单个就有几十 KB，读回成本是双份的。
    try:
        raws = r.mget(keys)
    except Exception:
        raws = []
    for raw in raws or []:
        if not raw:
            continue
        try:
            entries.append(json.loads(raw))
        except Exception:
            continue
    _warn_semantic_growth(len(keys), sum(len(x or "") for x in (raws or [])))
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



PAGE_PREFIX = "page:"
# 页面正文的缓存时长。搜索/抓取都可能写它，一小时足够一轮对话复用。
PAGE_TTL = 3600


def page_get(url: str) -> dict | None:
    """按 URL 取缓存的页面正文：`{"text", "source", "chars"}`，miss 返回 None。

    `source` 区分来源：
      - `"fetch"`：真抓过全文
      - `"search"`：搜索结果自带的正文节选（DeepSeek 搜索一次就带回正文，
        所以这里不再只由 fetch 写入）
    调用方据此判断"能不能直接当全文用"。
    """
    r = _get_redis()
    if r is None or not url:
        return None
    try:
        raw = r.get(f"{PAGE_PREFIX}{_key_hash(url)}")
        return json.loads(raw) if raw else None
    except Exception:
        return None


def page_set(url: str, text: str, source: str, ttl: int = PAGE_TTL) -> None:
    """把一页正文按 URL 缓存（搜索节选与抓取全文共用一把键，靠 `source` 区分）。"""
    if not url or not text:
        return
    r = _get_redis()
    if r is None:
        return
    try:
        r.set(
            f"{PAGE_PREFIX}{_key_hash(url)}",
            json.dumps({"url": url, "text": text, "source": source,
                        "chars": len(text)}, ensure_ascii=False),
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
    key = f"{QA_PREFIX}{user_id}:{_key_hash(query)}"
    try:
        emb = _embed(query)
        r.set(
            key,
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
        # 索引里**只放向量和指针**：一条缓存带 1~2k 字正文，几千条就是几 MB 的
        # 倒排索引，而检索只需要 user + 向量 + 指针。
        idx = _qa_index(len(emb))
        if idx is not None:
            import numpy as _np

            # hash 存储里向量必须是 float32 的字节串（传 list 会被 redisvl 拒掉）
            idx.load([{"id": f"{user_id}:{_key_hash(query)}", "user": user_id, "ref": key,
                       "emb": _np.asarray(emb, dtype="float32").tobytes()}],
                     id_field="id", ttl=QA_TTL)
    except Exception:
        pass


def warn_if_eviction_unsafe() -> None:
    """启动自检：内存写满时 Redis 会不会**直接拒写**（`noeviction`）。只读，失败静默。

    为什么值得查：我们所有写缓存的地方都把异常吞掉了（`except: pass`），
    所以策略是 `noeviction` 时的表现不是报错，而是"缓存不再更新、悄悄变慢"。

    **为什么不直接在代码里 `CONFIG SET volatile-lru`**：
      1. `maxmemory-policy` 是**实例级**的，不是 per-db、也不是 per-key-prefix；
      2. 默认部署里这个 Redis 还存着 LangGraph 的**会话检查点**，而检查点同样带 TTL
         （`checkpoint_ttl_minutes`，默认 30 天）—— 也就是说它们**也在 volatile 集合里**；
      3. `volatile-lru` 按"最近使用"淘汰，缓存每分钟都在写（很"新"），而三天没聊的
         会话很"旧" —— 内存一紧，先被淘汰的会是用户的会话，留下的却是能重算的缓存。
         方向正好是反的。
    所以正确顺序是**先隔离再设**：把缓存指到独立实例（`CACHE_REDIS_URL`），
    再在那个实例上设 `volatile-lru`。改服务器配置属于部署动作，不该由应用启动偷偷做。

    托管 Redis 常常禁掉 `CONFIG GET`，读不到就跳过，不当成错误。
    """
    r = _get_redis()
    if r is None:
        return
    try:
        policy = str((r.config_get("maxmemory-policy") or {}).get("maxmemory-policy") or "")
        maxmem = int((r.config_get("maxmemory") or {}).get("maxmemory") or 0)
    except Exception:
        logger.debug("[cache] 读不到 maxmemory-policy（托管实例常见），跳过淘汰策略自检")
        return
    if maxmem <= 0:
        return              # 没设上限就不会触发淘汰，这条告警只会是噪音
    if policy != "noeviction":
        logger.info("[cache] Redis 淘汰策略 %s（maxmemory %.0fMB）", policy, maxmem / 1048576)
        return
    if settings.cache_redis_is_isolated():
        logger.warning(
            "[cache] 缓存实例是 noeviction 且设了 maxmemory（%.0fMB）：写满后新增缓存会"
            "全部失败，而下游把异常吞了，表现只是越来越慢。缓存已在独立实例上，"
            "直接设 CONFIG SET maxmemory-policy volatile-lru 即可（每个 key 都带 TTL）。",
            maxmem / 1048576,
        )
        return
    logger.warning(
        "[cache] Redis 是 noeviction 且设了 maxmemory（%.0fMB）：写满后新增缓存会全部失败，"
        "而下游把异常吞了，表现只是越来越慢。**先别直接设 volatile-lru** —— 这个实例还存着"
        "会话检查点，它们也带 TTL，LRU 会先淘汰「几天没聊的会话」而不是每分钟都在写的缓存。"
        "建议：用 CACHE_REDIS_URL 把缓存指到独立实例，再在那上面设 volatile-lru。",
        maxmem / 1048576,
    )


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


_QA_INDEX_NAME = "starforge_qa_vec"
_QA_VEC_PREFIX = "qavec:"
_qa_state: dict = {"index": None, "dims": None, "broken": False}
_qa_lock = threading.Lock()


def _qa_index(dims: int):
    """问答缓存的向量索引（懒创建）。不可用返回 None —— 调用方退回全表扫描。"""
    st = _qa_state
    if st["broken"]:
        return None
    if st["index"] is not None and st["dims"] == dims:
        return st["index"]
    with _qa_lock:
        if st["broken"]:
            return None
        if st["index"] is not None and st["dims"] == dims:
            return st["index"]
        try:
            from redisvl.index import SearchIndex
            from redisvl.schema import IndexSchema

            schema = IndexSchema.from_dict({
                "index": {"name": _QA_INDEX_NAME, "prefix": _QA_VEC_PREFIX,
                          "storage_type": "hash"},
                "fields": [
                    {"name": "user", "type": "tag"},
                    {"name": "ref", "type": "tag"},
                    {"name": "emb", "type": "vector",
                     "attrs": {"dims": int(dims), "algorithm": "flat",
                               "datatype": "float32", "distance_metric": "cosine"}},
                ],
            })
            idx = SearchIndex(schema, redis_client=_get_redis())
            if not idx.exists():
                idx.create(overwrite=False)
            st.update(index=idx, dims=int(dims))
            return idx
        except Exception:
            # 没有 RediSearch / 建索引失败：退回扫描，功能不受影响，只是慢
            logger.warning("问答缓存向量索引不可用，退回全表扫描", exc_info=True)
            st["broken"] = True
            return None


def _qa_get_scan(user_id: str, query: str, threshold: float) -> dict | None:
    """老实现：扫全部 qa key 逐条算余弦。只在向量索引不可用时兜底。

    先确认"真有条目"再付 embedding —— 缓存空着的时候那次网络往返纯属浪费。
    """
    r = _get_redis()
    if r is None:
        return None
    keys = list(r.scan_iter(f"{QA_PREFIX}{user_id}:*", count=_SCAN_COUNT))
    if not keys:
        return None
    try:
        emb = _embed(query)
    except Exception:
        return None
    best_data, best_sim = None, threshold
    for key in keys:
        try:
            data = json.loads(r.get(key))
            sim = _cosine(emb, data["emb"])
        except Exception:
            continue
        if sim > best_sim:
            best_sim, best_data = sim, data
    if best_data is not None:
        best_data = {**best_data, "sim": best_sim}
    return best_data


def qa_get(user_id: str, query: str, threshold: float = 0.7) -> dict | None:
    """问答缓存检索：返回与 query 最相似（余弦 >= threshold）的条目 dict，miss 返回 None。

    走向量索引（KNN + user 过滤），不再 `SCAN qa:*` 全表扫描 —— 那种写法每问一次都要
    把全部缓存读回 Python 逐条算余弦，缓存一多就是 O(N) 的网络 + CPU。
    """
    if not _SEMANTIC_CACHE:
        return None
    r = _get_redis()
    if r is None:
        return None

    # 先看索引里有没有东西，再决定要不要付 embedding —— 缓存空了以后第一条查询
    # 不该白调一次外部接口（一次就是 150ms 起的网络往返）。
    from starforge.core import store as _store

    idx = _qa_index(_qa_state["dims"] or _store.DIM)
    if idx is not None:
        try:
            if int((idx.info() or {}).get("num_docs") or 0) == 0:
                return None
        except Exception:
            pass

    if idx is None:
        return _qa_get_scan(user_id, query, threshold)

    try:
        emb = _embed(query)
    except Exception:
        return None

    try:
        from redisvl.query import VectorQuery
        from redisvl.query.filter import Tag

        hits = idx.query(VectorQuery(
            vector=emb, vector_field_name="emb",
            # 必须显式要 `ref`：默认只回分数，拿不到正文指针
            return_fields=["ref"],
            filter_expression=Tag("user") == user_id,
            return_score=True, num_results=1,
        ))
    except Exception:
        logger.warning("问答缓存向量检索失败，退回全表扫描", exc_info=True)
        return _qa_get_scan(user_id, query, threshold)

    if not hits:
        return None
    hit = hits[0]
    # COSINE 距离 = 1 - 余弦相似度
    sim = 1.0 - float(hit.get("vector_distance", 1.0))
    if sim < threshold:
        return None
    raw = r.get(hit.get("ref") or "")
    if raw is None:
        # 索引指针还在、正文已过期或被删：当 miss，顺手清掉这条指针
        try:
            idx.drop_documents([hit["id"]])
        except Exception:
            pass
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    return {**data, "sim": sim}
