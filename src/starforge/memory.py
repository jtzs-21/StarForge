"""
长期记忆模块 —— 基于 SQLite 的向量检索存储

设计思路：
  - 用 SQLite 持久化（文件存储，重启不丢）
  - 用余弦相似度做语义检索（不依赖外部向量数据库）
  - 支持 RAG 切分：长文本自动切块再存储

存储结构：
  memories 表 = (id, topic, content, sources, embedding)
  - id       : 唯一标识（MD5(topic:i)，同 topic 的不同块不会冲突）
  - topic    : 记忆主题（如"用户家乡"、"木星大红斑"）
  - content  : 记忆正文
  - sources  : 来源链接（JSON）
  - embedding: 1024 维向量（JSON）
"""

import hashlib
import json
import sqlite3
from pathlib import Path

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

from starforge.config import settings

# 数据库文件位置：项目根目录下的 starforge_memory.db
DB_PATH = Path(__file__).parent.parent.parent / "starforge_memory.db"


# ============================================================
# 数据库基础操作
# ============================================================

def _get_db() -> sqlite3.Connection:
    """
    获取 SQLite 数据库连接（每次操作都开/关，简单可靠）。

    "CREATE TABLE IF NOT EXISTS" 是幂等操作：
    表存在 → 跳过；表不存在 → 新建。
    多次调用不会重复建表。
    """
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            topic TEXT,
            content TEXT,
            sources TEXT,
            embedding BLOB
        )
    """)
    return conn


# ============================================================
# 向量化（Embedding）
# ============================================================

def _embed(text: str) -> list[float]:
    """
    把文字转成 1024 维向量（调用阿里云 embedding API）。

    向量的作用：让计算机理解"语义"。
    例：'木星大红斑' 和 '木星风暴' 的向量很接近，
        而 '木星' 和 '用户家乡' 的向量距离很远。
    这样就能用向量距离判断"相关性"。
    """
    client = OpenAI(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        http_client=httpx.Client(trust_env=False),  # 阿里云国内可达，绕过代理
    )
    return client.embeddings.create(model=settings.embedding_model, input=text).data[0].embedding


# ============================================================
# 向量相似度计算
# ============================================================

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    余弦相似度：判断两个向量有多"像"。

    原理：把向量想象成空间中的两个箭头，
    余弦相似度 = 两个箭头夹角的余弦值。
    - 1.0 = 方向完全一致（完全相关）
    - 0.0 = 完全垂直（毫不相关）
    - -1.0 = 方向完全相反（完全不相关）

    公式：cos(θ) = (a·b) / (|a| × |b|)
    - a·b = 点积 = 对应元素相乘再求和
    - |a| = 模 = 各元素平方和的平方根
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


# ============================================================
# RAG 切分
# ============================================================

def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """
    把长文本切成适合向量化的块（标准 RAG 切分）。

    为什么切分？
    - 长文档压成一个向量会"语义模糊"（什么都像，什么都不突出）
    - 切成小块后，每块有自己的向量，检索精度更高

    参数说明：
    - chunk_size=500：每块约 500 字符（太大语义模糊，太小信息不完整）
    - chunk_overlap=100：相邻块重叠 100 字符（避免"一句话被切在中间"）
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)


# ============================================================
# 存储（写入）
# ============================================================

def save_research(topic: str, content: str | list[str], sources: list[str] | None = None) -> None:
    """
    存研究结论：长内容先切分，每块一条记忆。

    参数：
    - topic: 记忆主题（如"用户家乡"），用于后续检索和去重
    - content: 长文本或已切分的列表（自动判断）
    - sources: 来源链接（可选）

    关键逻辑：
    1. content 如果是长字符串 → 先切分成多个块
    2. 每块用 MD5(topic:i) 作为 id（同一 topic 的不同块不会冲突）
    3. 调用 _embed 把文本转成向量
    4. REPLACE INTO：同 id 的记录会被覆盖（不是重复插入）
    """
    texts = content if isinstance(content, list) else split_text(content)
    conn = _get_db()
    for i, text in enumerate(texts):
        # MD5 截断取前 12 位作为 id（短但唯一）
        key = hashlib.md5(f"{topic}:{i}".encode()).hexdigest()[:12]
        emb = _embed(text)
        conn.execute(
            "REPLACE INTO memories (id, topic, content, sources, embedding) VALUES (?, ?, ?, ?, ?)",
            (key, topic, text, json.dumps(sources or []), json.dumps(emb)),
        )
    conn.commit()  # 写入磁盘（不 commit 数据会丢）
    conn.close()


# ============================================================
# 检索（读取）
# ============================================================

def search_research(query: str, limit: int = 3) -> list[dict]:
    """
    按语义检索相关研究结论。

    流程：
    1. 把查询词转成向量
    2. 取出数据库里所有记忆的向量
    3. 逐一计算与查询的余弦相似度
    4. 按相似度降序排序，返回 top N

    返回格式：[{"entity": {"topic": ..., "text": ..., "sources": ...}, "score": 0.829}, ...]
    """
    query_emb = _embed(query)
    conn = _get_db()
    rows = conn.execute("SELECT id, topic, content, sources, embedding FROM memories").fetchall()
    conn.close()

    scored = []
    for row in rows:
        emb = json.loads(row[4])
        score = _cosine_similarity(query_emb, emb)
        scored.append({
            "entity": {"topic": row[1], "text": row[2], "sources": json.loads(row[3])},
            "score": score,
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:limit]


# ============================================================
# 统计
# ============================================================

def memory_count() -> int:
    """返回记忆库当前记录数（Web 界面侧边栏实时显示）。"""
    conn = _get_db()
    count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    conn.close()
    return count
