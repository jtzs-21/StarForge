"""JEV 分诊的端点配置与失败降级（离线：桩掉 HTTP，不联网）。"""

import asyncio
import time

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


# ── 结果缓存：同一句话的第二遍不该再花一次 1 秒 ────────────────────────────
# 端点实测不认 `X-OpenRouter-Cache`（三次同样请求 1.03/1.16/1.07s，没有命中特征），
# 而路由参数（`:nitro` / `preferred_max_latency`）对 `typesafe/jev-1.14` 也无意义 ——
# 它在 OpenRouter 上只有 1 个 provider。缓存只能放在我们自己进程里。

class _CountingClient:
    """只数调用次数，不关心请求内容。"""

    def __init__(self, posts: list, payload, fail: bool = False):
        self._posts = posts
        self._payload = payload
        self._fail = fail

    async def post(self, url, headers=None, json=None, timeout=None):
        self._posts.append(json)
        if self._fail:
            raise RuntimeError("upstream down")
        return _Resp(self._payload)


def _counting(monkeypatch, posts, payload=_OK, fail=False):
    monkeypatch.setattr(
        jev_router.httpx, "AsyncClient",
        lambda *a, **kw: _CountingClient(posts, payload, fail))


def test_repeat_question_hits_the_cache(monkeypatch):
    """同一问题 + 同一判据 → 只发一次请求。"""
    monkeypatch.setenv("JEV_CACHE_TTL", "3600")
    jev_router.reset_cache()
    posts: list = []
    _counting(monkeypatch, posts)

    first = asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    second = asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))

    assert len(posts) == 1, f"第二次没命中缓存，发了 {len(posts)} 次"
    assert first == second and first.choice == "observe"


def test_cache_off_means_one_request_every_time(monkeypatch):
    """`JEV_CACHE_TTL=0` 时必须回到"每次都问"（评测要真实时延和真实判定）。"""
    monkeypatch.setenv("JEV_CACHE_TTL", "0")
    jev_router.reset_cache()
    posts: list = []
    _counting(monkeypatch, posts)

    for _ in range(2):
        assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is not None
    assert len(posts) == 2, f"关掉缓存后仍然只发了 {len(posts)} 次"


def test_cache_key_includes_the_criteria(monkeypatch):
    """判据改了，路由结论可能就变 —— 这种命中会让新判据失效，必须分开算。"""
    monkeypatch.setenv("JEV_CACHE_TTL", "3600")
    jev_router.reset_cache()
    posts: list = []
    _counting(monkeypatch, posts)

    asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    asyncio.run(jev_router.classify("今晚看木星", {**_CRITERIA, "chat": "闲聊"}))
    assert len(posts) == 2, f"判据变了还命中缓存（只发了 {len(posts)} 次）"


def test_failures_are_not_cached(monkeypatch):
    """上游挂了不能把"没结论"记住 —— 否则一次抖动会毒化这个问题的后续请求。"""
    monkeypatch.setenv("JEV_CACHE_TTL", "3600")
    jev_router.reset_cache()
    posts: list = []
    _counting(monkeypatch, posts, fail=True)
    assert asyncio.run(jev_router.classify("今晚看木星", _CRITERIA)) is None

    _counting(monkeypatch, posts)          # 换成会成功的上游
    hint = asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    assert hint is not None and hint.choice == "observe"


def test_expired_entry_is_refetched(monkeypatch):
    monkeypatch.setenv("JEV_CACHE_TTL", "0.01")
    jev_router.reset_cache()
    posts: list = []
    _counting(monkeypatch, posts)

    asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    time.sleep(0.02)
    asyncio.run(jev_router.classify("今晚看木星", _CRITERIA))
    assert len(posts) == 2, "过期条目没被重新取"


def test_cache_is_bounded(monkeypatch):
    """缓存有上限，别让长跑进程把用户问过的每句话都留在内存里。"""
    monkeypatch.setenv("JEV_CACHE_TTL", "3600")
    jev_router.reset_cache()
    _counting(monkeypatch, [])

    for i in range(jev_router._CACHE_MAX + 20):
        asyncio.run(jev_router.classify(f"问题{i}", _CRITERIA))
    assert len(jev_router._cache) <= jev_router._CACHE_MAX


# ── 等待预算：分诊慢就别拖着首字一起慢 ────────────────────────────────────
# JEV 跑在首字之前，那个并行窗口要等三路都回来。`JEV_TIMEOUT=8` 的真实含义是
# "最坏情况下首字多等 8 秒"，而 2 秒后才到的分诊结论已经没有价值（它只省一次
# 约 0.7s 的总指挥调用）。

def test_budget_caps_the_configured_timeout(monkeypatch):
    monkeypatch.setenv("JEV_TIMEOUT", "8")
    monkeypatch.delenv("JEV_BUDGET", raising=False)
    assert jev_router.budget() == 2.5, "默认预算没生效，等于允许 JEV 拖 8 秒"


def test_budget_never_exceeds_the_transport_timeout(monkeypatch):
    monkeypatch.setenv("JEV_TIMEOUT", "1")
    monkeypatch.setenv("JEV_BUDGET", "5")
    assert jev_router.budget() == 1.0


def test_budget_can_be_raised_back(monkeypatch):
    """要恢复"等到底"，设 JEV_BUDGET 即可（不写死）。"""
    monkeypatch.setenv("JEV_TIMEOUT", "8")
    monkeypatch.setenv("JEV_BUDGET", "8")
    assert jev_router.budget() == 8.0


def test_budget_survives_a_garbage_value(monkeypatch):
    monkeypatch.setenv("JEV_TIMEOUT", "4")
    monkeypatch.setenv("JEV_BUDGET", "香蕉")
    assert jev_router.budget() == 2.5
