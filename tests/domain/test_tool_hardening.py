"""工具安全、时效与领域结果的离线回归。"""

from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from starforge.config import settings
from starforge.tools import fetch as F
from starforge.tools import web_tools as W
from starforge.tools.search import FallbackProvider, SearchResult
from starforge.tools.contract import is_failure


def test_search_without_firecrawl_still_uses_configured_provider(monkeypatch):
    class Provider:
        def __init__(self, key):
            assert key == "tavily-test"
        def search(self, query, max_results=5):
            return [SearchResult(url="https://example.com", title="资料", content="正文")]
    monkeypatch.setattr(settings, "deepseek_api_key", "")   # 否则 DeepSeek 会抢先真实出网
    monkeypatch.setattr(settings, "firecrawl_api_key", "")
    monkeypatch.setattr(settings, "tavily_api_key", "tavily-test")
    monkeypatch.setattr(settings, "bocha_api_key", "")
    monkeypatch.setattr(W, "TavilyProvider", Provider)
    monkeypatch.setattr(W, "semantic_get", lambda _: None)
    monkeypatch.setattr(W, "semantic_set", lambda *a, **kw: None)
    result = W.search_web.invoke({"query": "木星"})
    assert "https://example.com" in result
    assert not is_failure(result)


def test_empty_provider_result_falls_back():
    class Empty:
        def search(self, *args, **kwargs):
            return []
    class Good:
        def search(self, *args, **kwargs):
            return [SearchResult(url="https://example.com", title="资料", content="正文")]
    assert FallbackProvider([Empty(), Good()]).search("木星")


def test_resolved_internal_addresses_are_rejected(monkeypatch):
    monkeypatch.setattr(F.socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(F.UnsafeURL):
        F.public_target("https://example.com")


def test_fetch_revalidates_redirect_before_sending_next_request(monkeypatch):
    calls = []
    def response(request):
        calls.append(request)
        return httpx.Response(302, headers={"location": "http://127.0.0.1/"})
    client = httpx.Client(transport=httpx.MockTransport(response))
    monkeypatch.setattr(F.httpx, "Client", lambda **kw: client)
    monkeypatch.setattr(F.socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("8.8.8.8", 443))])
    with pytest.raises(F.UnsafeURL):
        F.fetch_text("https://example.com")
    assert len(calls) == 1
    assert calls[0].url.host == "8.8.8.8"
    assert calls[0].headers["host"] == "example.com"
    assert calls[0].extensions["sni_hostname"] == "example.com"


def test_fetch_limits_body_before_extraction(monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, headers={"content-length": str(F.MAX_PAGE_BYTES + 1)})))
    monkeypatch.setattr(F.httpx, "Client", lambda **kw: client)
    monkeypatch.setattr(F.socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("8.8.8.8", 443))])
    with pytest.raises(ValueError, match="体积过大"):
        F.fetch_text("https://example.com")


def test_unsafe_local_fetch_never_uses_cloud_fallback(monkeypatch):
    def unsafe(_):
        raise F.UnsafeURL("不允许的目标")
    monkeypatch.setattr(W, "fetch_text", unsafe)
    monkeypatch.setattr(W, "fetch_via_cloud", lambda _: pytest.fail("不应走云兜底"))
    W._local_dead_hosts.clear()
    assert is_failure(W.fetch_web_page.invoke({"url": "https://example.com"}))


def test_polar_day_has_no_invented_dark_window():
    from starforge.sources.tonight import _dark_window, format_tonight
    assert _dark_window(78.2, 15.6, datetime(2026, 6, 21, 12, tzinfo=timezone.utc)) is None
    assert "没有天文暗夜" in format_tonight("极昼地点", {
        "items": [], "window": None, "reason": "没有天文暗夜",
    })


def test_observe_recomputes_relative_time_every_call(monkeypatch):
    from starforge.tools import observe_tools as O
    calls = []
    monkeypatch.setattr(O, "plan_observation", lambda *args: calls.append(args) or "观测结果")
    O.observe_sky.invoke({"target": "国际空间站"})
    O.observe_sky.invoke({"target": "国际空间站"})
    assert len(calls) == 2


def test_shadowed_satellite_is_not_recommended(monkeypatch):
    import starforge.sources.astronomy as A
    from starforge.sources import sky_satellite as S
    t = A._ts.from_datetime(datetime(2026, 10, 21, 12, tzinfo=timezone.utc))
    satellite = SimpleNamespace(at=lambda _: SimpleNamespace(is_sunlit=lambda _: False))
    monkeypatch.setattr(S, "build", lambda _: satellite)
    monkeypatch.setattr(S, "scan", lambda *a, **kw: [{"peak_time": t}])
    monkeypatch.setattr(A, "_sun_times", lambda *a: (None, 8 * 3600))
    monkeypatch.setattr(A, "_is_dark", lambda *a: True)
    assert "没有天黑后且卫星受阳光照射的过境" in A.plan_observation("国际空间站", "北京")


def test_apod_default_uses_latest_without_forcing_business_date(monkeypatch):
    from starforge.tools import nasa_tools as N
    keys, dates = [], []
    monkeypatch.setattr(N, "cache_get", lambda key: keys.append(key) or None)
    monkeypatch.setattr(N, "cache_set", lambda *a, **kw: None)
    monkeypatch.setattr(N, "apod", lambda date: dates.append(date) or "APOD")
    result = N.nasa_apod.invoke({})
    assert dates == [""]
    assert keys == ["nasa:apod:v6:latest"]
    assert "最新可用" in result
