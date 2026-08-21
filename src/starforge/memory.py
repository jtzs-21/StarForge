import hashlib

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.store.memory import InMemoryStore
from openai import OpenAI

from starforge.config import settings

NAMESPACE = ("research",)


def _embed(text: str) -> list[float]:
    client = OpenAI(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        http_client=httpx.Client(trust_env=False),
    )
    return client.embeddings.create(model=settings.embedding_model, input=text).data[0].embedding


_store = InMemoryStore(index={"dims": 1024, "embed": _embed})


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
    texts = content if isinstance(content, list) else split_text(content)
    for i, text in enumerate(texts):
        key = hashlib.md5(f"{topic}:{i}".encode()).hexdigest()[:12]
        _store.put(
            NAMESPACE,
            key=key,
            value={"topic": topic, "text": text, "sources": sources or []},
            index=[text],   # 传文本，store 内部用 embed 函数自动转成向量
        )


def search_research(query: str, limit: int = 3) -> list[dict]:
    """按语义检索相关研究结论。"""
    results = _store.search(NAMESPACE, query=query, limit=limit)
    return [{"entity": r.value} for r in results] if results else []


def memory_count() -> int:
    """返回记忆库当前记录数。"""
    results = _store.search(NAMESPACE, limit=1000)
    return len(results) if results else 0
