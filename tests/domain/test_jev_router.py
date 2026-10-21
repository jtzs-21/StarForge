"""JEV 分诊的端点配置与失败降级（离线：桩掉 HTTP，不联网）。"""

import asyncio

import pytest

from starforge.orchestration import jev_router

_CRITERIA = {"observe": "观星", "research": "查资料"}


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.request = None

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError("boom", request=None, response=None)

    def json(self):
        return self._payload


def _client(monkeypatch, resp=None, exc=None, seen=None):
    """把 httpx.AsyncClient 换成记录请求的假客户端。"""

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            if seen is not None:
                seen.update({"url": url, "headers": headers or {}, "json": json or {}})
            if exc is not None:
                raise exc
            return resp

    monkeypatch.setattr(jev_router.httpx, "AsyncClient", _Client)


_OK = {
    "model": "test-model",
    "answers": {
        "route": {"type": "choice", "choice": "observe", "confidence": 0.9},
        "is_compound": {"type": "noul", "noul": 0.2},
    },
}


def test_endpoint_defaults_to_typesafe(monkeypatch):
    """没有任何环境变量时必须回到 typesafe，不能悄悄连别的服务。"""
    for key in ("JEV_API_URL", "JEV_MODEL", "JEV_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    url, model, timeout = jev_router.endpoint()
    assert "typesafe.ai" in url and model == jev_router.DEFAULT_MODEL and timeout == 1.5


def test_endpoint_reads_env(monkeypatch):
    """换端点是纯配置行为，不改代码。"""
    monkeypatch.setenv("JEV_API_URL", "https://example.test/v1/classifier")
    monkeypatch.setenv("JEV_MODEL", "demo-classifier")
    monkeypatch.setenv("JEV_TIMEOUT", "8")
    assert jev_router.endpoint() == ("https://example.test/v1/classifier", "demo-classifier", 8.0)


def test_typesafe_without_key_skips(monkeypatch):
    """连 typesafe 却没配 key：直接弃权，不发无意义的请求。"""
    monkeypatch.setenv("JEV_API_URL", "https://api.typesafe.ai/v1/systemone")
    for name in jev_router.KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None
    assert seen == {}


def test_compatible_endpoint_needs_no_key(monkeypatch):
    """兼容端点（Simple Jev 公共 demo）不需要 Authorization，也要能出结果。"""
    monkeypatch.setenv("JEV_API_URL", "https://example.test/v1/classifier")
    monkeypatch.setenv("JEV_MODEL", "demo-classifier")
    for name in jev_router.KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)

    hint = asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    assert hint is not None and hint.choice == "observe" and hint.confidence == pytest.approx(0.9)
    assert hint.model == "test-model"
    assert "Authorization" not in seen["headers"]
    assert seen["json"]["model"] == "demo-classifier"


def test_http_failure_returns_none(monkeypatch):
    """上游 5xx 不能让分诊抛异常，只能弃权。"""
    monkeypatch.setenv("JEV_API_URL", "https://example.test/v1/classifier")
    _client(monkeypatch, resp=_Resp({}, status=500))
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None


def test_transport_error_returns_none(monkeypatch):
    monkeypatch.setenv("JEV_API_URL", "https://example.test/v1/classifier")
    _client(monkeypatch, exc=RuntimeError("timeout"))
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None


def test_switch_off_disables_call(monkeypatch):
    """三态开关关掉时一次请求都不发。"""
    monkeypatch.setenv("JEV_FASTPATH_MODE", "off")
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None
    assert seen == {}


def test_empty_choice_returns_none(monkeypatch):
    """上游返回空标签时按弃权处理，别把空字符串当路由。"""
    monkeypatch.setenv("JEV_API_URL", "https://example.test/v1/classifier")
    payload = {"answers": {"route": {"choice": ""}, "is_compound": {"noul": 0}}}
    _client(monkeypatch, resp=_Resp(payload))
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None


def test_jev_api_key_wins_over_legacy_name(monkeypatch):
    """JEV_API_KEY 优先于历史名 TYPESAFE_API_KEY：现在装的可能是别家的 key。"""
    monkeypatch.setenv("JEV_API_KEY", "new-key")
    monkeypatch.setenv("TYPESAFE_API_KEY", "old-key")
    assert jev_router.api_key() == "new-key"


def test_legacy_key_still_works(monkeypatch):
    """没有新变量名时回落到历史名，老部署不用改配置。"""
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.setenv("TYPESAFE_API_KEY", "old-key")
    assert jev_router.api_key() == "old-key"


def test_key_reaches_authorization_header(monkeypatch):
    """key 必须真的进 Authorization 头 —— 走代理端点时这是唯一鉴权方式。"""
    monkeypatch.setenv("JEV_API_URL", "https://openrouter.ai/api/alpha/decisions")
    monkeypatch.setenv("JEV_API_KEY", "sk-or-test")
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is not None
    assert seen["headers"]["Authorization"] == "Bearer sk-or-test"
