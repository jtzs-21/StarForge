"""
长期记忆模块 —— 基于 Mem0 + Milvus 的分层记忆系统

设计思路（ L0-L3 语义金字塔）：
  L0 原始对话   → LangGraph conversation 字段（短期）
  L1 原子事实   → Mem0 add() 内部 LLM 自动从回答提取
  L2 场景块     → Mem0 + Milvus 向量库（长期，跨会话）
  L3 用户画像   → SQLite user_profile 表（家乡/兴趣/偏好）

存储结构：
  - Milvus collection "starforge_memory"：Mem0 管理，存向量 + metadata(topic/sources)
  - SQLite starforge_memory.db：user_profile 表存用户画像
"""

import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# 必须在 import mem0 前禁用遥测（mem0.telemetry 在模块导入时读取该变量）
os.environ["MEM0_TELEMETRY"] = "false"

from mem0 import Memory
from pymilvus import MilvusClient

from starforge.cache import cache_get, cache_set, invalidate_qa_for_topic
from starforge.config import settings

logger = logging.getLogger("starforge")

# 数据库文件位置：项目根目录下的 starforge_memory.db
DB_PATH = Path(__file__).parent.parent.parent / "starforge_memory.db"

# Mem0 collection 名
COLLECTION = "starforge_memory"
# 单用户身份：从配置读（settings.user_id，默认 starforge），改 .env USER_ID 即可换身份
USER_ID = settings.user_id

_mem: Memory | None = None
# 懒加载需加锁：LangGraph 的同步节点跑在工作线程（已实测），后台记忆线程又是另一个线程。
# 无锁时两个线程可同时通过 _mem is None，各建一个 Memory 实例——后续 flush/写入路径可能
# 分裂到不同实例，导致落盘保证失效。
_mem_lock = threading.Lock()


def _get_memory() -> Memory:
    """懒加载 Mem0（连接 Milvus + 阿里云 embedding + DeepSeek 提取）。线程安全。"""
    global _mem
    if _mem is not None:      # 快路径：已初始化则不加锁
        return _mem
    with _mem_lock:
        if _mem is None:      # 双检：等锁期间可能已被其他线程建好
            _mem = Memory.from_config({
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": settings.deepseek_model,
                        "api_key": settings.deepseek_api_key,
                        "openai_base_url": settings.deepseek_base_url,
                    },
                },
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": settings.embedding_model,
                        "api_key": settings.embedding_api_key,
                        "openai_base_url": settings.embedding_base_url,
                        "embedding_dims": 1024,
                    },
                },
                "vector_store": {
                    "provider": "milvus",
                    "config": {
                        "url": settings.milvus_uri,
                        "token": "",
                        "collection_name": COLLECTION,
                        "embedding_model_dims": 1024,
                        "metric_type": "COSINE",
                    },
                },
            })
    return _mem


def _milvus_client() -> MilvusClient:
    """直连 Milvus 做统计/删除（绕过 Mem0 的事实提取）。

    consistency_level="Session"：确保数据立即可见
    （默认 Bounded staleness 允许 ~5 秒延迟，会导致写入后查询不到）。
    """
    return MilvusClient(
        uri=settings.milvus_uri,
        token="",
        consistency_level="Session",
    )


# ============================================================
# L2 长期记忆（Mem0 + Milvus）
# ============================================================

def save_research(topic: str, content: str | list[str], sources: list[str] | None = None, infer: bool = True, user_id: str = USER_ID) -> None:
    """
    存研究结论（L2 场景块）。infer=True 时 Mem0 内部会自动提取事实（L1）。

    content 为长字符串时先切分，每块一条记忆（RAG 定位更准）。
    infer=False 直接存原文（不 LLM 改写）：用于需要保留原语言/原措辞的场景
    （如测评 seed 用中文原文，避免被提取成英文导致中文问句语义距离偏大）。
    """
    texts = content if isinstance(content, list) else split_text(content)
    mem = _get_memory()
    for text in texts:
        for attempt in range(3):  # 网络抖动重试（连接 DeepSeek/DashScope 偶发失败）
            try:
                result = mem.add(
                    text,
                    user_id=user_id,
                    metadata={"topic": topic, "sources": sources or []},
                    infer=infer,
                )  # infer=True 默认：LLM 提取原子事实（L1）
                # 兜底：LLM 偶发返回空 memory（没提取出事实）导致 add 静默不写入时，
                # 用 infer=False 直接存原文，保证记忆不丢
                if not (result or {}).get("results"):
                    mem.add(
                        text,
                        user_id=user_id,
                        metadata={"topic": topic, "sources": sources or []},
                        infer=False,
                    )
                break  # 写入成功，跳出重试
            except Exception as exc:
                if attempt == 2:  # 3 次都失败才放弃
                    logger.warning("记忆写入失败（已重试3次）: %s", exc)
                    raise
                logger.warning("记忆写入第%d次失败，2秒后重试: %s", attempt + 1, exc)
                time.sleep(2)
    # 用 Mem0 自己的 client flush，确保写入落盘、立即可见
    # （我们自己的 _milvus_client flush 不到 Mem0 的写入管道）
    mem.vector_store.client.flush(COLLECTION)
    invalidate_qa_for_topic(topic)  # 数据更新：失效依赖该主题的 qa 缓存，避免命中旧记忆


# 时间衰减配置
DECAY_DAYS = 30          # 超过 30 天开始衰减
DECAY_RATE = 0.02        # 每天衰减 2%（指数衰减，约 35 天后权重降到一半）


def _age_days(created_at: str | None) -> float:
    """把 Mem0 的 created_at 字符串转成"距今多少天"。"""
    if not created_at:
        return 0.0
    try:
        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - dt).total_seconds() / 86400
    except (ValueError, TypeError):
        return 0.0


def search_research(
    query: str,
    limit: int = 5,
    include_old: bool = False,
    min_score: float = 0.75,
    user_id: str = USER_ID,
) -> list[dict]:
    """按语义相似度（semantic_score）返回相关记忆。

    返回格式：[{"entity": {"topic": ..., "text": ..., "sources": ..., "semantic_score": ...}, "score": 0.829}, ...]

    Mem0 的 Memory.search(explain=True) 同时返回融合分（语义+BM25+实体 ÷max_possible）
    和纯语义分 semantic_score（未÷2）。融合分对中文不友好：BM25 按空格分词，中文几乎
    不命中，相关记忆融合分被压到 0.4-0.5，与不相关（0.29-0.35）难区分。这里统一用
    semantic_score 做主分数：相关 0.7-0.85、不相关 0.29-0.35，区分干净。
    score 字段直接存 semantic_score，保证调用方看哪个字段都是同一分数。

    规则：
    1. 相关度阈值：semantic_score < min_score（默认 0.6）丢弃
    2. 时间衰减：超过 30 天的记忆，分数乘 exp(-DECAY_RATE * 超出的天数)
    3. 软删除：超过 30 天的旧记忆默认不返回（除非 include_old=True，
       即用户显式询问历史时）
    """
    key = f"mem:{query}:{limit}:{include_old}:{min_score}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    mem = _get_memory()
    # 多取一些候选，供衰减后重排；explain=True 拿 semantic_score（语义分数）
    for attempt in range(3):  # 网络抖动重试（连接 embedding/向量库偶发失败）
        try:
            hits = mem.search(query, limit=max(limit * 3, 10), filters={"user_id": user_id}, explain=True)
            results = hits.get("results", []) if isinstance(hits, dict) else hits
            break
        except Exception as exc:
            if attempt == 2:  # 3 次都失败才降级，不让主流程问答中断（agent 走联网兜底）
                logger.warning("记忆检索失败（重试3次仍失败），降级为无记忆: %s", exc)
                return []
            logger.warning("记忆检索第%d次失败，2秒后重试: %s", attempt + 1, exc)
            time.sleep(2)
    out = []
    for h in results:
        meta = h.get("metadata", {}) if isinstance(h, dict) else {}
        score = h.get("score", 0) if isinstance(h, dict) else 0
        #explain=True时可取score_details里的semantic_score（语义分数），若score_details为空则取融合分数避免出错
        semantic_score = (h.get("score_details") or {}).get("semantic_score", score) if isinstance(h, dict) else score
        if semantic_score < min_score:  # 相关度阈值：语义分低于阈值不相关，丢弃
            continue
        age = _age_days(h.get("created_at", "")) if isinstance(h, dict) else 0.0
        if age > DECAY_DAYS and not include_old:  # 软删除：旧记忆默认不返回
            continue
        if age > DECAY_DAYS:  # 时间衰减：旧记忆权重下降
            semantic_score *= 0.98 ** (age - DECAY_DAYS)
        out.append({
            "entity": {
                "topic": meta.get("topic", ""),
                "text": h.get("memory", "") if isinstance(h, dict) else str(h),
                "sources": meta.get("sources", []),
                "semantic_score": semantic_score,
            },
            "score": semantic_score,  # 统一存语义分（不再用融合分，消除双分数）
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    result = out[:limit]
    cache_set(key, result, ttl=60)  # 短 TTL：写频繁场景下避免缓存长期过期，且不因写而全失效
    return result


def memory_count() -> int:
    """返回 Milvus 记忆库当前记录数（实际可见实体数）。

    用 query 计数而非 row_count：row_count 含删除残留（逻辑删除后未
    compaction 的实体），会滞后于真实可见数。
    """
    client = _milvus_client()
    if not client.has_collection(COLLECTION):
        return 0
    res = client.query(COLLECTION, filter="", output_fields=["id"], limit=10000)
    return len(res)


def delete_research(topic: str) -> int:
    """删除指定主题的记忆，返回删除条数。"""
    client = _milvus_client()
    if not client.has_collection(COLLECTION):
        return 0
    res = client.delete(
        collection_name=COLLECTION,
        filter=f'metadata["topic"] == "{topic}"',
    )
    return int(res.get("delete_count", 0))


# ============================================================
# RAG 切分（长文档分块）
# ============================================================

def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """
    把长文本切成适合向量化的块（标准 RAG 切分）。

    为什么切分？
    - 长文档压成一个向量会"语义模糊"（什么都像，什么都不突出）
    - 切成小块后，每块有自己的向量，检索精度更高
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)


# ============================================================
# L3 用户画像（SQLite）
# ============================================================

def _get_profile_db() -> sqlite3.Connection:
    """获取画像库连接（user_profile 表）。"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_profile (
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT,
            updated_at REAL,
            PRIMARY KEY (user_id, key)
        )
    """)
    # 兼容早期单用户表（无 user_id 列）：补列
    cols = [r[1] for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()]
    if "user_id" not in cols:
        conn.execute("ALTER TABLE user_profile ADD COLUMN user_id TEXT DEFAULT 'starforge'")
    return conn


def save_profile(key: str, value: str, user_id: str = USER_ID) -> None:
    """存一条用户画像（如家乡/兴趣）。"""
    conn = _get_profile_db()
    conn.execute(
        "REPLACE INTO user_profile (user_id, key, value, updated_at) VALUES (?, ?, ?, ?)",
        (user_id, key, value, time.time()),
    )
    conn.commit()
    conn.close()


def load_profiles(user_id: str = USER_ID) -> list[dict]:
    """返回全部用户画像，如 [{"key": "家乡", "value": "武汉"}, ...]。"""
    conn = _get_profile_db()
    rows = conn.execute(
        "SELECT key, value FROM user_profile WHERE user_id = ?", (user_id,)
    ).fetchall()
    conn.close()
    return [{"key": r[0], "value": r[1]} for r in rows]


def list_research(limit: int = 50) -> list[dict]:
    """列出 Milvus 记忆库全部记忆。

    正文在 metadata.data（Mem0 存储正文的字段），
    created_at/updated_at 也在 metadata 里（Mem0 自动写入）。
    """
    client = _milvus_client()
    if not client.has_collection(COLLECTION):
        return []
    res = client.query(
        COLLECTION,
        filter='',
        output_fields=['id', 'metadata'],
        limit=limit,
    )
    return [{
        "id": r["id"],
        "topic": r.get("metadata", {}).get("topic", ""),
        "text": r.get("metadata", {}).get("data", ""),
        "sources": r.get("metadata", {}).get("sources", []),
        "created_at": r.get("metadata", {}).get("created_at", ""),
    } for r in res]


def list_topics() -> list[dict]:
    """列出记忆库所有主题及条数（供前端下拉框）。

    返回：[{"topic": "木星大红斑", "count": 10}, ...]，按条数降序。
    """
    client = _milvus_client()
    if not client.has_collection(COLLECTION):
        return []
    res = client.query(
        COLLECTION,
        filter='',
        output_fields=['metadata'],
        limit=10000,
    )
    counts: dict[str, int] = {}
    for r in res:
        topic = r.get("metadata", {}).get("topic", "")
        counts[topic] = counts.get(topic, 0) + 1
    return [
        {"topic": t, "count": n}
        for t, n in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    ]


def list_by_topic(topic: str, limit: int = 100) -> list[dict]:
    """列出指定主题下的全部记忆条目。"""
    client = _milvus_client()
    if not client.has_collection(COLLECTION):
        return []
    res = client.query(
        COLLECTION,
        filter=f'metadata["topic"] == "{topic}"',
        output_fields=['id', 'metadata'],
        limit=limit,
    )
    return [{
        "id": r["id"],
        "text": r.get("metadata", {}).get("data", ""),
        "sources": r.get("metadata", {}).get("sources", []),
        "created_at": r.get("metadata", {}).get("created_at", ""),
    } for r in res]
