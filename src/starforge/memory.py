import hashlib

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pymilvus import MilvusClient

from starforge.config import settings

DATABASE = "starforge"
COLLECTION = "research_memories"
DIM = 1024


def embed(text: str) -> list[float]:
    """把文字转成 1024 维向量。"""
    client = OpenAI(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        http_client=httpx.Client(trust_env=False),   # 阿里云国内可达，绕代理
    )
    resp = client.embeddings.create(model=settings.embedding_model, input=text)
    return resp.data[0].embedding


def _client() -> MilvusClient:
    """连接 Milvus，确保专用数据库存在并切换到它。"""
    client = MilvusClient(uri=settings.milvus_uri)
    if DATABASE not in client.list_databases():
        client.create_database(db_name=DATABASE)
    client.use_database(db_name=DATABASE)
    return client


def ensure_collection() -> None:
    """确保记忆集合存在（没有就建）。"""
    client = _client()
    if not client.has_collection(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            dimension=DIM,
            metric_type="COSINE",
            enable_dynamic_field=True,
        )


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """把长文本切成适合向量化的块（标准 RAG 切分）。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)


def save_research(topic: str, content: str | list[str], sources: list[str] | None = None) -> None:
    """存研究结论：长内容先切分，每块一条记忆。"""
    ensure_collection()
    client = _client()
    texts = content if isinstance(content, list) else split_text(content)
    data = []
    for i, text in enumerate(texts):
        data.append({
            "id": int(hashlib.md5(f"{topic}:{i}".encode()).hexdigest()[:8], 16),
            "topic": topic,
            "text": text,
            "vector": embed(text),
            "sources": sources or [],
            "chunk_index": i,
        })
    if data:
        client.upsert(collection_name=COLLECTION, data=data)
        client.flush(collection_name=COLLECTION)


def search_research(query: str, limit: int = 3) -> list[dict]:
    """按语义检索相关研究结论。"""
    ensure_collection()
    client = _client()
    hits = client.search(
        collection_name=COLLECTION,
        data=[embed(query)],
        limit=limit,
        output_fields=["text", "sources"],
    )
    return hits[0] if hits else []


def memory_count() -> int:
    """返回记忆库当前记录数。"""
    ensure_collection()
    client = _client()
    return client.get_collection_stats(COLLECTION)["row_count"]
