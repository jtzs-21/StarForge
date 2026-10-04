"""Redis 缓存模块 —— 外部调用点的可选加速层。

- **可选依赖**：Redis 不可用时所有缓存函数静默降级（返回 miss），业务照常，不抛异常。
- **短 TTL**：写频繁场景下不因每次写入而全失效，只保留"短时间内重复查询"的价值。
"""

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

# 语义层（qa:* / semantic:*）总开关。测评必须关：这两层跨题共享，后面的题会吃到前面
# 同主题题的产物，结果依赖题目顺序、不可复现。`--clean-redis` 挡不住 —— 它只在开跑前
# 清一次，而这些键是在跑的过程中被填进去的。
_SEMANTIC_CACHE = True


def set_semantic_cache(enabled: bool) -> None:
    """开关语义缓存（L1 qa:* + L3 semantic:*，读写都关）。

    测评等需要题目相互独立的场景传 False。生产环境保持开启——
    同一个用户 1 小时内问相关问题时复用搜索结果是想要的。
    """
    global _SEMANTIC_CACHE
    _SEMANTIC_CACHE = enabled


_r = None  # None=未初始化，False=不可用，Redis=可用
# 加锁理由：LangGraph 工作线程与后台记忆线程会并发进来，无锁时各自建连接，
# 且 _r=False 的降级判断会互相覆盖。
_r_lock = threading.Lock()


def _get_redis():
    global _r
    if _r is not None:        # 快路径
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
    """生成稳定的缓存 key 哈希。

    不能用内置 hash()：它带随机盐（PYTHONHASHSEED），重启后同一字符串哈希不同
    → 跨进程写入的缓存 key 对不上、永远 miss。
    """
    return hashlib.md5(s.encode("utf-8")).hexdigest()


# ============ 语义缓存（embedding 余弦相似度匹配） ============
# 解决"措辞不同但语义相同"的复用（"太阳的东升西落"/"太阳的起落"）。
#
# 阈值 0.7：中文的语义相似度整体偏低（0.8~0.92 是英文经验值）。实测 40 道真题两两
# 配对，不相关题 p90 只有 0.53，0.7 落在干净空隙里 —— 别凭感觉收紧，收紧会把
# "同主题不同问法"这种最有价值的复用打掉。

SEMANTIC_PREFIX = "semantic:"

# `scan_iter` 的 COUNT。**必须显式给** —— 不给的话 redis-py 用服务端默认值 10，
# 于是"扫完一轮"要走上千次往返。
#
# 根因：`SCAN` 遍历的是**整个键空间**，`MATCH` 只过滤"返回哪些"，不减少遍历量。
# 所以扫 8 个缓存键的成本，取决于这个库里一共有多少个键（绝大多数是 LangGraph
# 的检查点）—— 实测 30698 键时 1.233s、5555 键时 0.233s，几乎成正比。
#
# 500 的依据（2026-09-20 实测 + 社区经验）：同一次扫描，默认 COUNT 1.233s、
# COUNT=500 0.035s（35 倍）。redis-cli --scan 自己也是 1000，取 500 是在
# "减少往返"与"单次不让服务端扫太久"之间折中。见 redis/redis-py#1102。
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


@lru_cache(maxsize=512)  #同样的参数第二次进来，函数体一行都不执行，直接把上次的返回值交出去。
def _embed_cached(query: str) -> tuple[float, ...]:
    """带进程内记忆化的 embedding。

    **为什么值得**：一轮 `load_memory_node` 会对同一段提问嵌 4 次（qa_get /
    search_research / semantic_get 各一条路径，还有重试），每次都是一次网络往返
    （实测单次 0.5~1.7s），而这 4 次的结果必然完全相同。

    embedding 是确定性的（无采样、无温度）→ 同文本必同向量，记忆化安全。
    `lru_cache` 自带线程安全；512 条足够覆盖单次会话的全部查询。
    返回 tuple 而非 list：否则调用方改一下，就污染了缓存里那个共享对象。
    """
    resp = _get_embed_client().embeddings.create(model=settings.embedding_model, input=query)
    return tuple(resp.data[0].embedding)


def _embed(query: str) -> list[float]:
    """调阿里 DashScope 生成 query 的 embedding 向量（与记忆系统同一模型）。

    带进程内缓存；返回新 list，调用方可安全持有/传递。
    """
    return list(_embed_cached(query))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def semantic_get_stats(query: str, threshold: float = 0.7) -> tuple[str | None, dict]:
    """语义缓存检索（带命中遥测）。返回 (结果或 None, 统计)。

    统计字段：`candidates`（候选条数）、`best`（最高余弦，无论过没过阈；
    无候选/embed 失败为 None）、`threshold`、`hit`、`embed_fail`。
    **为什么要 stats**：L3 复活命中率异常低（20 热轮仅 3 命中），而日志只能
    看到 L1/L2 —— 没有候选、相似度差一点、还是代码逻辑错，三种情况完全
    分不开，"键不匹配"就只能停在假设。

    行为与 `semantic_get` 严格一致：命中判据同为**余弦 > threshold**（严格
    大于），先扫候选再决定要不要嵌入（没候选不付 embedding 的网络往返）。
    """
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
    if not entries:          # 没有候选：直接 miss，不付 embedding
        return None, {"candidates": 0, "best": None, "threshold": threshold,
                      "hit": False, "embed_fail": False}
    try:
        emb = _embed(query)
    except Exception:
        return None, {"candidates": len(entries), "best": None,
                      "threshold": threshold, "hit": False, "embed_fail": True}
    # 追踪**全局**最高分（原实现在阈值内才更新，未过阈的 best_score 拿不到 ——
    # 而"差一点过阈"恰恰是遥测要回答的问题），最后统一判命中。
    best, best_sim, nearest_query = None, -1.0, None
    for data in entries:
        try:
            sim = _cosine(emb, data["emb"])
        except Exception:
            continue
        if sim > best_sim:
            best_sim, best = sim, data["result"]
            # 最近候选的**原始查询词**：只有把两边的词摆在一起，"改写幅度大 /
            # 时效词不同 / embedding 对中文短句偏低"才能分辨 —— 分数本身
            # 只能证明"相似度不足"，证明不了根因（旧条目无该字段记 "?" 兼容）。
            nearest_query = str(data.get("query") or "?")
    hit = best_sim > threshold      # 与原行为一致：严格大于
    stats = {"candidates": len(entries),
             "best": (best_sim if best is not None else None),
             "threshold": threshold, "hit": hit, "embed_fail": False,
             "nearest": nearest_query}
    return (best if hit else None), stats


def semantic_get(query: str, threshold: float = 0.7):
    """语义缓存检索：返回与 query 最相似（余弦 > threshold）的缓存结果。

    薄包装 `semantic_get_stats`（只要结果的调用方用它，如 `search_web`）。
    线性扫描所有语义缓存条目（数据量小，几十条内可接受）。Redis 不可用时返回 None。
    """
    return semantic_get_stats(query, threshold)[0]


def semantic_set(query: str, result: str, ttl: int) -> None:
    """写入一条语义缓存：query 的 embedding + 结果 + **原始查询词**。
    Redis 不可用或失败时静默忽略。

    `query` 单独留一份（不只存 embedding）：遥测要在 miss 时展示最近候选
    用的是哪个词，才能把"为什么没匹配上"归因到具体差异（见 semantic_get_stats）。
    """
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


# ============ 问答缓存（L1：高频问题 → 记忆片段） ============
# 三级缓存的第一层：跨会话的高频相似问题直接命中，省 Milvus 检索 + 联网。
# 与 semantic 同构（embedding 匹配），但**按 user_id 隔离** —— 存的是记忆片段
# （因人而异），不能跨身份共用。

QA_PREFIX = "qa:"
QA_TTL = 86400 * 7  # 7 天：高频问题跨会话持久命中


def qa_set(user_id: str, query: str, memory_text: str, old_memory: str = "", old_topic: str = "", topics: list | None = None) -> None:
    """写一条问答缓存：query 的 embedding + 记忆片段 + 最相关旧记忆 + 覆盖的主题。

    topics：这条缓存依赖的主题列表（用于 save_research 后按主题精确失效，
    避免更新一个主题误伤所有其他问题的缓存）。
    """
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
    """按主题失效问答缓存：删掉所有依赖该主题的 qa 缓存条目。

    save_research 写入 Milvus 后调用，保证更新后不再命中旧记忆缓存。
    只删含该 topic 的条目，其他主题的缓存保留（tag-based 精确失效）。
    """
    if not topic:
        return
    r = _get_redis()
    if r is None:
        return
    try:
        for k in r.scan_iter(f"{QA_PREFIX}*", count=_SCAN_COUNT):
            try:
                d = json.loads(r.get(k))
                # topics（新格式）或 old_topic（旧格式兜底）命中即失效：
                # topics 是召回片段涉及的全部主题，old_topic 是其中最相关的一条
                if topic in d.get("topics", []) or d.get("old_topic") == topic:
                    r.delete(k)
            except Exception:
                continue
    except Exception:
        pass


def qa_get(user_id: str, query: str, threshold: float = 0.7) -> dict | None:
    """问答缓存检索：返回与 query 最相似（余弦 >= threshold）的条目 dict，miss 返回 None。

    返回 {"memory_text", "old_memory", "old_topic"}。

    **先扫候选，再看要不要嵌入**（2026-09-13 性能修复）：原写法先 `_embed(query)`
    再 scan，于是缓存为空时也要先付一次 embedding（实测 0.6~5.5 秒，占掉一轮问候
    首字 ~8s 的大半）。缓存本就是"命中才省钱"，没有候选时连嵌入都不该做。
    """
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
    if not entries:          # 没有候选：直接 miss，不付 embedding
        return None
    try:
        emb = _embed(query)
    except Exception:
        return None
    best_data, best_sim = None, threshold
    for data in entries:
        try:
            sim = _cosine(emb, data["emb"])   # 原写法算了两遍（判断一次、赋值又一次）
        except Exception:
            continue
        if sim > best_sim:
            best_sim, best_data = sim, data
    return best_data
