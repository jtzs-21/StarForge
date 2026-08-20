import hashlib

import httpx
from openai import OpenAI
from pymilvus import MilvusClient

from starforge.config import settings

DATABASE = "starforge"        # 专用数据库（隔离 StarForge 的记忆）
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
            metric_type="COSINE",     # 余弦相似度
            enable_dynamic_field=True,  #允许存附加字段（text，source）
        )



def save_research(topic: str, summary: str, sources: list[str] | None = None) -> None:
    """把一条研究结论存入记忆库。"""
    ensure_collection()
    client = _client()
    text = f"{topic}：{summary}"
    topic_id = int(hashlib.md5(topic.encode()).hexdigest()[:8], 16)  # 同一主题稳定 id
    client.upsert(
        collection_name=COLLECTION,
        data=[{
            "id": topic_id,
            "text": text,
            "vector": embed(text),
            "sources": sources or [],
        }],
    )
    client.flush(collection_name=COLLECTION)   # Milvus 不即时落盘，手动确保写入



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
