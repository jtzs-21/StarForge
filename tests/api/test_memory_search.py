from fastapi.testclient import TestClient

from starforge.api import app
from starforge.config import settings
from starforge.sources import memory as M


def test_memory_search_keeps_dense_and_lexical_hits(redis_cache, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "api_token", "synthetic-token")
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(M, "hybrid_recall", lambda *args, **kwargs: [
        {"id": "lexical", "topic": "词面主题", "text": "词面召回",
         "metadata": {"sources": ["https://example.invalid/lexical"]},
         "cosine": None, "sparse_rank": 1, "rank_score": 0.03},
        {"id": "dense", "topic": "向量主题", "text": "向量召回",
         "metadata": {"sources": ["https://example.invalid/dense"]},
         "cosine": 0.84, "sparse_rank": None, "rank_score": 0.02},
    ])

    response = TestClient(app).post(
        "/api/memory/search", json={"query": "合成问题"},
        headers={"Authorization": "Bearer synthetic-token"},
    )

    assert response.status_code == 200
    assert response.json() == {"error": None, "hits": [
        {"topic": "词面主题", "text": "词面召回", "semantic_score": None,
         "sources": ["https://example.invalid/lexical"]},
        {"topic": "向量主题", "text": "向量召回", "semantic_score": 0.84,
         "sources": ["https://example.invalid/dense"]},
    ]}
