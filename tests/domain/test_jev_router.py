"""JEV 分诊的端点配置与失败降级（离线：桩掉 HTTP，不联网）。"""

import asyncio

import pytest

from starforge.orchestration import jev_router

_CRITERIA = {"observe": "观星", "research": "查资料"}
_URL = "https://gateway.test/v1/decisions"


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

        async def post(self, url, headers=None, json=None, timeout=None):
            if seen is not None:
                seen.update({"url": url, "headers": headers or {}, "json": json or {}})
            if exc is not None:
                raise exc
            return resp

    monkeypatch.setattr(jev_router.httpx, "AsyncClient", _Client)


@pytest.fixture(autouse=True)
def _gateway_env(monkeypatch):
    """默认给用例一对可用的地址与密钥。

    缺任何一项 `classify` 都会在发请求前弃权，HTTP 层的用例就测不到东西了。
    专门验证「缺配置」的用例自己删掉即可。
    """
    monkeypatch.setenv("JEV_API_URL", _URL)
    monkeypatch.setenv("JEV_API_KEY", "test-key")
    monkeypatch.delenv("JEV_MODEL", raising=False)
    monkeypatch.delenv("JEV_TIMEOUT", raising=False)


_OK = {
    "model": "test-model",
    "answers": {
        "route": {
            "type": "choice",
            "choice": "observe",
            "confidence": 0.9,
            "probabilities": {"observe": 0.9, "research": 0.07, "chat": 0.03},
        },
        "is_compound": {"type": "noul", "noul": 0.2},
    },
}


def test_endpoint_has_no_default_url(monkeypatch):
    """没有环境变量时地址为空 —— 不配就不发请求，不能留写死的默认目标。"""
    monkeypatch.delenv("JEV_API_URL", raising=False)
    url, model, timeout = jev_router.endpoint()
    assert url == ""
    assert model == jev_router.DEFAULT_MODEL and timeout == 4.0


def test_endpoint_reads_env(monkeypatch):
    """换端点是纯配置行为，不改代码。"""
    monkeypatch.setenv("JEV_API_URL", _URL)
    monkeypatch.setenv("JEV_MODEL", "demo-classifier")
    monkeypatch.setenv("JEV_TIMEOUT", "8")
    assert jev_router.endpoint() == (_URL, "demo-classifier", 8.0)


def test_missing_url_skips(monkeypatch):
    """没配地址：直接弃权，一次请求都不发。"""
    monkeypatch.delenv("JEV_API_URL", raising=False)
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None
    assert seen == {}


def test_missing_key_skips(monkeypatch):
    """有地址没密钥：同样不发请求，别指望服务端 401 兜底。"""
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None
    assert seen == {}


def test_success_parses_answers(monkeypatch):
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)

    hint = asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    assert hint is not None
    assert hint.choice == "observe" and hint.confidence == pytest.approx(0.9)
    assert hint.compound_p == pytest.approx(0.2) and hint.is_compound is False
    assert hint.model == "test-model"
    assert seen["url"] == _URL and seen["json"]["model"] == jev_router.DEFAULT_MODEL


def test_probabilities_are_kept_for_diagnosis(monkeypatch):
    """全标签分布要留下来：低置信度时靠它区分「标签边界模糊」与「模型判错」。"""
    _client(monkeypatch, resp=_Resp(_OK))
    hint = asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    assert hint.probabilities["observe"] == pytest.approx(0.9)
    assert hint.probabilities["chat"] == pytest.approx(0.03)


def test_response_without_probabilities_is_tolerated(monkeypatch):
    """老版本不返回 probabilities，不能因此抛异常。"""
    payload = {
        "answers": {
            "route": {"type": "choice", "choice": "observe", "confidence": 0.95},
            "is_compound": {"type": "noul", "noul": 0.1},
        }
    }
    _client(monkeypatch, resp=_Resp(payload))
    hint = asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    assert hint is not None and hint.probabilities == {}


def test_http_failure_returns_none(monkeypatch):
    """上游 5xx 不能让分诊抛异常，只能弃权。"""
    _client(monkeypatch, resp=_Resp({}, status=500))
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None


def test_transport_error_returns_none(monkeypatch):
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
    payload = {"answers": {"route": {"choice": ""}, "is_compound": {"noul": 0}}}
    _client(monkeypatch, resp=_Resp(payload))
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None


def test_key_reaches_authorization_header(monkeypatch):
    """密钥必须真的进 Authorization 头 —— 网关端点只认这一种鉴权。"""
    monkeypatch.setenv("JEV_API_KEY", "sk-test-123")
    seen: dict = {}
    _client(monkeypatch, resp=_Resp(_OK), seen=seen)
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is not None
    assert seen["headers"]["Authorization"] == "Bearer sk-test-123"
