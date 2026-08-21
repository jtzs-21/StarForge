import hashlib
import json
import sqlite3
from pathlib import Path

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

from starforge.config import settings

DB_PATH = Path(__file__).parent.parent.parent / "starforge_memory.db"


def _get_db() -> sqlite3.Connection:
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


def _embed(text: str) -> list[float]:
    client = OpenAI(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        http_client=httpx.Client(trust_env=False),
    )
    return client.embeddings.create(model=settings.embedding_model, input=text).data[0].embedding


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len,
    )
    return splitter.split_text(text)


def save_research(topic: str, content: str | list[str], sources: list[str] | None = None) -> None:
    texts = content if isinstance(content, list) else split_text(content)
    conn = _get_db()
    for i, text in enumerate(texts):
        key = hashlib.md5(f"{topic}:{i}".encode()).hexdigest()[:12]
        emb = _embed(text)
        conn.execute(
            "REPLACE INTO memories (id, topic, content, sources, embedding) VALUES (?, ?, ?, ?, ?)",
            (key, topic, text, json.dumps(sources or []), json.dumps(emb)),
        )
    conn.commit()
    conn.close()


def search_research(query: str, limit: int = 3) -> list[dict]:
    query_emb = _embed(query)
    conn = _get_db()
    rows = conn.execute("SELECT id, topic, content, sources, embedding FROM memories").fetchall()
    conn.close()
    scored = []
    for row in rows:
        emb = json.loads(row[4])
        score = _cosine_similarity(query_emb, emb)
        scored.append({"entity": {"topic": row[1], "text": row[2], "sources": json.loads(row[3])}, "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:limit]


def memory_count() -> int:
    conn = _get_db()
    count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    conn.close()
    return count
