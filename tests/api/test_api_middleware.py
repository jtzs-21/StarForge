"""HTTP 中间件顺序（离线，不触网、不碰 Milvus）。"""

import pytest
from fastapi.testclient import TestClient

from starforge.config import settings

@pytest.fixture
def gated(monkeypatch):
    """打开 API_TOKEN，让鉴权中间件真的拦下来。"""
    monkeypatch.setattr(settings, "api_token", "test-token")
    from starforge.api import app

    return TestClient(app)

def test_health_is_open_without_token(gated):
    """/health 是开放路径（健康检查不该要 token）。"""
    assert gated.get("/health").status_code == 200

def test_protected_path_401_without_token(gated):
    assert gated.get("/api/memory/count").status_code == 401

def test_valid_token_passes(gated):
    """对的 token 要放行。"""
    r = gated.get("/api/memory/count", headers={"Authorization": "Bearer test-token"})
    assert r.status_code in (200, 500), f"对的 token 被拒了: {r.status_code}"

def test_401_carries_cors_headers(gated):
    """被拦下的 401 也必须带 CORS 头。"""
    r = gated.get("/api/memory/count", headers={"Origin": "https://example.com"})
    assert r.status_code == 401
    assert "access-control-allow-origin" in {k.lower() for k in r.headers}, \
        f"401 没有 CORS 头（鉴权在 CORS 外层）: {dict(r.headers)}"

def test_error_response_also_carries_cors_headers(gated):
    """404 同理 —— 异常响应也要能被跨域前端读到。"""
    r = gated.get("/api/does-not-exist",
                  headers={"Origin": "https://example.com", "Authorization": "Bearer test-token"})
    assert "access-control-allow-origin" in {k.lower() for k in r.headers}, \
        f"404 没有 CORS 头: {dict(r.headers)}"
