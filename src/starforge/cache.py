"""Redis 缓存模块 —— 外部调用点的可选加速层。

设计原则：
- **可选依赖**：Redis 不可用（未启动/连接失败）时，所有缓存函数静默降级
  （返回 miss），业务照常执行，不抛异常。
- **短 TTL**：缓存用短过期时间（如记忆检索 60s），写频繁场景下不因每次
  写入而全失效，只短暂保留"短时间内重复查询"的价值。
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

# 语义层（qa:* / semantic:*）总开关。
# **测评必须关掉**：这两层缓存是**跨题目共享**的，会让后面的题吃到前面同主题题的
# 产物，结果依赖题目顺序、不可复现。
# 同一个坑踩过两次 —— 第一次是跨会话工作记忆（**那块 2026-09-12 已整体删除**），
# 第二次就是下面这个：
#   测评跑到第 11 题 v2-teach-01（韦布望远镜"黑洞星"讲故事）时**零工具调用**、
#   轨迹断言失败。根因不是模型偷懒：第 1~3 题是同一主题，而研究员的提示词要求
#   "第一次 query 必须用用户的原始问题"，于是它的搜索词就是用户原句；
#   该搜索词与第 11 题问句相似度 0.767（>0.7），命中 L3 搜索结果缓存并注入
#   "以下是此前搜索到的资料（含来源）"，而 teach 提示词第 0 条写着
#   "若长期记忆已覆盖这个概念…不要调用搜索工具" —— 模型于是照做。
# `--clean-redis` 不够：它只在开跑前清一次，缓存是在这轮**期间**被填进去的。
_SEMANTIC_CACHE = True


def set_semantic_cache(enabled: bool) -> None:
    """开关语义缓存（L1 qa:* + L3 semantic:*，读写都关）。

    测评等需要题目相互独立的场景传 False。生产环境保持开启——
    同一个用户 1 小时内问相关问题时复用搜索结果是想要的。
    """
    global _SEMANTIC_CACHE
    _SEMANTIC_CACHE = enabled


_r = None  # None=未初始化，False=不可用，Redis=可用
# 懒加载需加锁：LangGraph 同步节点跑在工作线程，后台记忆线程是另一个线程，
# 无锁时可能各自建连接（多连接并非致命，但会重复握手、且 _r=False 的降级判断会互相覆盖）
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

    不能用内置 hash()：它对字符串带随机盐（PYTHONHASHSEED），不同进程/重启后
    同一字符串的哈希不同，会导致跨进程写入的缓存 key 对不上、永远 miss。
    hashlib.md5 跨进程稳定，同一字符串永远算出同一个 key。
    """
    return hashlib.md5(s.encode("utf-8")).hexdigest()


# ============ 语义缓存（embedding 余弦相似度匹配） ============
# 解决"措辞不同但语义相同"的查询复用（如"太阳的东升西落"/"太阳的起落"）。
# 中文 embedding 相关文本相似度偏低，阈值默认 0.7（业界 0.8~0.92 是英文经验值）。
#
# **0.7 这个值实测过，别再凭感觉收紧**（用测评集 40 道真实问题两两配对，780 对）：
#     不同题目的相似度：中位 0.399，p90 0.531，最大 0.809
#     超过 0.70 的只有 11 对（1.41%），且**全部是同主题不同问法**：
#       0.809 data-01↔data-02（都是 NASA 数据）、0.767/0.741/0.726 research↔teach
#       （同一件事的"研究报告"与"讲故事"两种问法）、0.756 observe-01↔observe-03、
#       0.733 observe-02↔observe-04（同为土星/木星观测）
# 也就是说 0.53（不相关题的 p90）与 0.70 之间有干净的空隙，阈值落在空隙里。
# 收紧它会把"同主题不同问法"这种**最有价值的复用**打掉。

SEMANTIC_PREFIX = "semantic:"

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
    """带进程内记忆化的 embedding。

    **为什么值得缓存**：实测一次 `load_memory_node` 会对**同一段提问文本调用 4 次**
    embedding —— qa_get / search_research / semantic_get 各走一条路径，还有重试。
    每次都是一次网络往返（实测单次 0.5~1.7s），而这 4 次的结果必然完全相同。

    embedding 是确定性的（无采样、无温度），同文本必然同向量，所以记忆化安全。
    `lru_cache` 自带线程安全，容量上限 512 条足够覆盖单次会话的全部查询。
    返回 tuple 而不是 list：否则调用方拿到的是缓存里的同一个对象，改一下会污染缓存。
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


def semantic_get(query: str, threshold: float = 0.7):
    """语义缓存检索：返回与 query 最相似（余弦 >= threshold）的缓存结果。

    线性扫描所有语义缓存条目（数据量小，几十条内可接受）。Redis 不可用时返回 None。
    """
    if not _SEMANTIC_CACHE:
        return None
    r = _get_redis()
    if r is None:
        return None
    try:
        emb = _embed(query)
    except Exception:
        return None
    best, best_sim = None, threshold
    for key in r.scan_iter(f"{SEMANTIC_PREFIX}*"):
        try:
            data = json.loads(r.get(key))
            sim = _cosine(emb, data["emb"])
            if sim > best_sim:
                best_sim, best = sim, data["result"]
        except Exception:
            continue
    return best


def semantic_set(query: str, result: str, ttl: int) -> None:
    """写入一条语义缓存：query 的 embedding + 结果。Redis 不可用或失败时静默忽略。"""
    if not _SEMANTIC_CACHE:
        return
    r = _get_redis()
    if r is None:
        return
    try:
        emb = _embed(query)
        r.set(
            f"{SEMANTIC_PREFIX}{_key_hash(query)}",
            json.dumps({"emb": emb, "result": result}, ensure_ascii=False),
            ex=ttl,
        )
    except Exception:
        pass


# ============ 问答缓存（L1：高频问题 → 记忆片段） ============
# 三级缓存流水线的第一层：跨会话高频相似问题直接命中，省 Milvus 检索 + 联网。
# 与 semantic 缓存同构（embedding 语义匹配），但按 user_id 隔离，存记忆片段
# 及"最相关旧记忆"（供记忆后处理判断 update）。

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
        for k in r.scan_iter(f"{QA_PREFIX}*"):
            try:
                d = json.loads(r.get(k))
                # topics（新格式）或 old_topic（旧格式兜底）命中即失效
                #topics存的是从milvus召回到的片段中所有涉及的主题，old_topic是其中最相关的一条
                if topic in d.get("topics", []) or d.get("old_topic") == topic:
                    r.delete(k)
            except Exception:
                continue
    except Exception:
        pass


def qa_get(user_id: str, query: str, threshold: float = 0.7) -> dict | None:
    """问答缓存检索：返回与 query 最相似（余弦 >= threshold）的条目 dict，miss 返回 None。

    返回 {"memory_text", "old_memory", "old_topic"}。

    **顺序很重要：先扫出候选，再看要不要嵌入**（2026-09-13 性能修复）。
    原写法是"先 `_embed(query)`、再 scan" —— 于是**缓存里一条都没有时也要先付一次
    embedding**。实测 `qa:` 前缀下 0 个键、而那次 embedding 要 0.6~5.5 秒，
    占掉一轮问候（首字 ~8s）的一大半。缓存本来就是"命中才省钱"，
    没有候选时连嵌入都不该做。
    """
    if not _SEMANTIC_CACHE:
        return None
    r = _get_redis()
    if r is None:
        return None
    entries = []
    for key in r.scan_iter(f"{QA_PREFIX}{user_id}:*"):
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
            sim = _cosine(emb, data["emb"])   # 原写法在这里算了两遍（判断一次、赋值又算一次）
        except Exception:
            continue
        if sim > best_sim:
            best_sim, best_data = sim, data
    return best_data
