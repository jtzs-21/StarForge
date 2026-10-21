"""前置分诊的端点配置与失败降级（离线：桩掉 HTTP，不联网）。"""

import asyncio

import pytest

from starforge.orchestration import fastpath

_CRITERIA = {"observe": "观星", "research": "查资料"}


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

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

    monkeypatch.setattr(fastpath.httpx, "AsyncClient", _Client)


_OK = {
    "model": "test-model",
    "answers": {
        "route": {"type": "choice", "choice": "observe", "confidence": 0.9},
        "is_compound": {"type": "noul", "noul": 0.2},
    },
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """每个用例从「没配端点」的干净状态开始。"""
    for name in ("FASTPATH_API_URL", "FASTPATH_MODEL", "FASTPATH_AUTH_TOKEN",
                 "FASTPATH_TIMEOUT", "FASTPATH_MODE"):
        monkeypatch.delenv(name, raising=False)


def test_endpoint_is_empty_without_config():
    """没配地址就不该猜一个默认服务；原地弃权比连错地方安全。"""
    url, model, timeout = fastpath.endpoint()
    assert url == ""
    assert model and timeout == 8.0


def test_endpoint_reads_env(monkeypatch):
    """换端点是纯配置行为，不改代码。"""
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    monkeypatch.setenv("FASTPATH_MODEL", "demo-classifier")
    monkeypatch.setenv("FASTPATH_TIMEOUT", "3")
    assert fastpath.endpoint() == ("https://example.test/v1/classifier", "demo-classifier", 3.0)


def test_unconfigured_endpoint_skips_request(monkeypatch):
    """没配端点：一次请求都不发。"""
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(fastpath.classify("今晚看木星", _CRITERIA)) is None
    assert seen == {}


def test_no_token_sends_no_authorization(monkeypatch):
    """免鉴权的兼容端点不该被塞一个空的 Bearer。"""
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)

    hint = asyncio.run(fastpath.classify("今晚看木星", _CRITERIA))
    assert hint is not None and hint.choice == "observe" and hint.confidence == pytest.approx(0.9)
    assert "Authorization" not in seen["headers"]


def test_token_is_sent_when_configured(monkeypatch):
    """需要鉴权的端点要带上 Bearer。"""
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    monkeypatch.setenv("FASTPATH_AUTH_TOKEN", "tok-123")
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)

    asyncio.run(fastpath.classify("今晚看木星", _CRITERIA))
    assert seen["headers"]["Authorization"] == "Bearer tok-123"


def test_model_from_env_reaches_payload(monkeypatch):
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    monkeypatch.setenv("FASTPATH_MODEL", "demo-classifier")
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)

    asyncio.run(fastpath.classify("今晚看木星", _CRITERIA))
    assert seen["json"]["model"] == "demo-classifier"


def test_http_failure_returns_none(monkeypatch):
    """上游 5xx 不能让分诊抛异常，只能弃权。"""
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    _client(monkeypatch, resp=_Resp({}, status=500))
    assert asyncio.run(fastpath.classify("今晚看木星", _CRITERIA)) is None


def test_transport_error_returns_none(monkeypatch):
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    _client(monkeypatch, exc=RuntimeError("timeout"))
    assert asyncio.run(fastpath.classify("今晚看木星", _CRITERIA)) is None


def test_switch_off_disables_call(monkeypatch):
    """三态开关关掉时一次请求都不发。"""
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    monkeypatch.setenv("FASTPATH_MODE", "off")
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(fastpath.classify("今晚看木星", _CRITERIA)) is None
    assert seen == {}


def test_empty_choice_returns_none(monkeypatch):
    """上游返回空标签时按弃权处理，别把空字符串当路由。"""
    monkeypatch.setenv("FASTPATH_API_URL", "https://example.test/v1/classifier")
    payload = {"answers": {"route": {"choice": ""}, "is_compound": {"noul": 0}}}
    _client(monkeypatch, resp=_Resp(payload))
    assert asyncio.run(fastpath.classify("今晚看木星", _CRITERIA)) is None
