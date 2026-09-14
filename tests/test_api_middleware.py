"""HTTP 中间件顺序（离线，不触网、不碰 Milvus）。

用 TestClient 直接打应用，验证**响应头**而不是读 `add_middleware` 的调用顺序——
顺序的实际效果才是要断言的东西（Starlette 的 add_middleware 是前插，
后加的在最外层，与"按调用顺序从外到内"的直觉相反）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from starforge.config import settings  # noqa: E402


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
    """对的 token 要放行。

    只断"不是 401"太松（404/500 都能过）。这里不断 200 是因为 `/api/memory/count`
    要连 Milvus，它不可用的环境里会是 500 —— 那仍然证明请求**穿过了**鉴权中间件。
    """
    r = gated.get("/api/memory/count", headers={"Authorization": "Bearer test-token"})
    assert r.status_code in (200, 500), f"对的 token 被拒了: {r.status_code}"


def test_401_carries_cors_headers(gated):
    """被拦下的 401 也必须带 CORS 头。

    中间件顺序决定这件事：Starlette 的 add_middleware 是**前插**，
    最后 add 的在最外层。若鉴权在 CORS 外层，它直接返回 401 就短路了，
    CORS 中间件根本没机会加头 —— 跨域浏览器于是只看到笼统的
    "Failed to fetch"，读不到 401 状态码和响应体里的说明。
    """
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
