"""NASA 请求与响应边界的离线测试。"""

from datetime import date as Date
import json

import httpx
import pytest

from starforge.config import settings
from starforge.sources import nasa
from starforge.tools import nasa_tools
from starforge.tools.contract import is_failure


@pytest.fixture(autouse=True)
def no_live_apod_sources(monkeypatch):
    """默认断开真实抓取：APOD 的后备源只有 RSS，联网会把单元测试变成外部依赖。"""
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("测试不访问真实 APOD 源")
    monkeypatch.setattr(nasa, "fetch_html", unavailable)


@pytest.fixture
def mock_nasa(monkeypatch):
    calls = []
    reply = {"status": 200, "data": {
        "title": "木星", "date": "2026-10-22", "explanation": "木星是太阳系最大的行星，表面的大红斑是一个持续数百年的反气旋风暴系统，风速远超地球上的任何风暴。",
        "media_type": "image", "url": "https://apod.nasa.gov/apod/image/jupiter.jpg",
    }}

    def handle(request):
        calls.append(request)
        if "body" in reply:
            return httpx.Response(reply["status"], text=reply["body"])
        return httpx.Response(reply["status"],
                              content=json.dumps(reply["data"], ensure_ascii=False).encode("utf-8"),
                              headers={"content-type": "application/json"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(nasa, "_client", lambda: client)
        monkeypatch.setattr(settings, "nasa_api_key", "private-nasa-test-key")
        yield calls, reply


# ── 数据校验：APOD 只从 RSS 取，字段与占位校验集中在这里 ───────────────────

_GOOD = {
    "title": "木星", "date": "2026-10-22", "explanation": "木星是太阳系最大的行星，表面的大红斑是一个持续数百年的反气旋风暴系统，风速远超地球上的任何风暴。",
    "media_type": "image", "url": "https://apod.nasa.gov/apod/image/jupiter.jpg",
}


def _validated(**overrides):
    data = dict(_GOOD)
    data.update(overrides)
    return nasa._apod_data(data, None)


@pytest.mark.parametrize("field,value", [
    ("title", " "), ("explanation", None), ("date", "not-a-date"),
    ("date", 0), ("date", "20261022"), ("date", "1995-06-15"),
    ("media_type", "html"), ("url", "javascript:alert(1)"),
    ("url", "https://user:password@example.com/image.jpg"),
])
def test_apod_rejects_invalid_fields(field, value):
    with pytest.raises(ValueError, match="数据不完整或格式无效"):
        _validated(**{field: value})


@pytest.mark.parametrize("title", ["NASA Science", " nasa   SCIENCE ", "Science@NASA",
                                   "Suggested Searches"])
def test_generic_site_title_is_not_astronomy_content(title):
    """站点标题不是作品标题 —— RSS 条目同样可能带回这种值。"""
    with pytest.raises(ValueError, match="疑似站点模板或占位内容"):
        _validated(title=title)


def test_page_boilerplate_is_not_an_explanation():
    with pytest.raises(ValueError, match="疑似站点模板或占位内容"):
        _validated(explanation="  Discover the cosmos!\nEach day a different image of our universe...")


@pytest.mark.parametrize("url", [
    "https://www.nasa.gov/wp-content/themes/nasa/assets/images/nasa-logo.svg",
    "https://science.nasa.gov/assets/nasa-logo.png?version=2",
    "https://nasa.gov/assets/%6easa-logo.svg",
])
def test_known_site_logo_is_rejected_even_with_complete_fields(url):
    with pytest.raises(ValueError, match="疑似站点模板或占位内容"):
        _validated(url=url)


def test_template_quote_inside_explanation_is_not_a_placeholder():
    """模板语出现在句子中间不算占位，否则会误伤正常说明。"""
    item = _validated(
        explanation='The observatory invites visitors to "Discover the cosmos!" in this image.'
    )
    assert item.title == "木星"


def test_apod_rejects_mismatched_response_date():
    with pytest.raises(ValueError, match="日期与请求日期不一致"):
        nasa._apod_data(dict(_GOOD), Date(2026, 10, 21))


@pytest.mark.parametrize("date", ["20261022", "2026-02-30", "1995-06-15", "tomorrow"])
def test_invalid_apod_query_is_rejected_before_network(date):
    """参数错误在发起请求前就要拒绝，不去碰网络。"""
    with pytest.raises(ValueError, match="APOD 日期须为"):
        nasa.apod(date)


def _feed(*items: str) -> str:
    return '<rss version="2.0"><channel>' + "".join(items) + "</channel></rss>"


def test_generic_title_across_multiple_dates_is_never_cached(monkeypatch):
    """占位内容不写缓存，免得「NASA Science」这类结果在缓存里躺 6 小时。"""
    writes = []
    monkeypatch.setattr(nasa_tools, "cache_get", lambda _: None)
    monkeypatch.setattr(nasa_tools, "cache_set", lambda *a, **kw: writes.append(a))
    monkeypatch.setattr(nasa, "fetch_html", lambda url, timeout=None: _feed(_feed_item(
        "APOD: 2026 October 22 &#8211; NASA Science",
        "https://science.nasa.gov/image-article/apod-2026-october-22-placeholder/",
        "同一段被错误复用的说明",
        "https://assets.science.nasa.gov/x.jpg?w=1280",
    )))
    result = nasa_tools.nasa_apod.invoke({"date": "2026-10-22"})
    assert is_failure(result)
    assert "无法核实该日期" in result
    assert writes == []


def test_pre_validation_cache_namespace_is_not_reused(monkeypatch):
    """旧版本缓存里可能是未校验的内容，不能直接复用。"""
    old = {"nasa:apod:v5:2026-10-22": "标题：NASA Science"}
    monkeypatch.setattr(nasa_tools, "cache_get", old.get)
    monkeypatch.setattr(nasa_tools, "cache_set", lambda *a, **kw: None)
    monkeypatch.setattr(nasa, "fetch_html", lambda url, timeout=None: _feed(_feed_item(
        "APOD: 2026 October 22 &#8211; 木星",
        "https://science.nasa.gov/image-article/apod-2026-october-22-jupiter/",
        "木星是太阳系最大的行星，表面的大红斑是一个持续数百年的反气旋风暴系统，风速远超地球上的任何风暴。",
        "https://assets.science.nasa.gov/jupiter.jpg?w=1280",
    )))
    result = nasa_tools.nasa_apod.invoke({"date": "2026-10-22"})
    assert "标题：木星" in result
    assert "NASA Science" not in result


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_do_not_expose_api_key(mock_nasa, status):
    """NEO 仍走 API 接口，失败消息不能带出密钥。"""
    _, reply = mock_nasa
    reply["status"] = status
    with pytest.raises(RuntimeError, match=f"HTTP {status}") as caught:
        nasa.neo_browse(1)
    assert "private-nasa-test-key" not in str(caught.value)
    assert "api_key" not in str(caught.value)


def test_transport_errors_are_sanitized(monkeypatch):
    class Client:
        def get(self, *args, **kwargs):
            raise httpx.ConnectError("failed https://api.nasa.gov/?api_key=private-key")

    monkeypatch.setattr(nasa, "_client", lambda: Client())
    with pytest.raises(RuntimeError, match="连接失败或超时") as caught:
        nasa.neo_browse(1)
    assert "private-key" not in str(caught.value)


def test_bad_response_is_not_cached_and_next_attempt_can_succeed(monkeypatch):
    writes = []
    reads = []
    state = {"fail": True}
    good = _feed(_feed_item(
        "APOD: 2026 October 22 &#8211; 木星",
        "https://science.nasa.gov/image-article/apod-2026-october-22-jupiter/",
        "木星是太阳系最大的行星，表面的大红斑是一个持续数百年的反气旋风暴系统，风速远超地球上的任何风暴。",
        "https://assets.science.nasa.gov/jupiter.jpg?w=1280",
    ))

    def fetch(url, timeout=None):
        if state["fail"]:
            raise httpx.ConnectError("temporary")
        return good

    monkeypatch.setattr(nasa, "fetch_html", fetch)
    monkeypatch.setattr(nasa_tools, "cache_get", lambda key: reads.append(key) or None)
    monkeypatch.setattr(nasa_tools, "cache_set", lambda *args, **kwargs: writes.append(args))

    assert is_failure(nasa_tools.nasa_apod.invoke({"date": "2026-10-22"}))
    assert writes == []
    state["fail"] = False
    assert not is_failure(nasa_tools.nasa_apod.invoke({"date": "2026-10-22"}))
    assert writes[0][0] == "nasa:apod:v6:2026-10-22"
    assert reads == ["nasa:apod:v6:2026-10-22"] * 2


def test_nasa_client_disables_environment_proxy_and_is_closed(monkeypatch):
    calls = []
    class Client:
        closed = False
        def close(self):
            self.closed = True
    client = Client()
    nasa._client.cache_clear()
    monkeypatch.setattr(nasa.httpx, "Client", lambda **kwargs: calls.append(kwargs) or client)
    try:
        nasa.close_client()
        assert calls == []
        assert nasa._client() is nasa._client()
        assert len(calls) == 1
        assert calls[0]["trust_env"] is False
        assert calls[0]["timeout"].connect == 5.0
        nasa.close_client()
        assert client.closed
        assert nasa._client.cache_info().currsize == 0
        nasa.close_client()
        assert len(calls) == 1
    finally:
        nasa._client.cache_clear()


@pytest.mark.parametrize("background_fails", [False, True])
def test_app_shutdown_closes_nasa_even_when_background_cleanup_fails(monkeypatch, background_fails):
    import asyncio
    from starforge.api import app, lifespan
    from starforge.orchestration import multiagent

    calls = []
    monkeypatch.setattr(type(settings), "validate_web", lambda _: [])
    async def cleanup():
        calls.append("background")
        if background_fails:
            raise RuntimeError("cleanup error")
    monkeypatch.setattr(multiagent, "close_background_tasks", cleanup)
    monkeypatch.setattr(nasa, "close_client", lambda: calls.append("nasa"))
    async def run():
        async with lifespan(app):
            assert calls == []
    if background_fails:
        with pytest.raises(RuntimeError, match="cleanup error"):
            asyncio.run(run())
    else:
        asyncio.run(run())
    assert calls == ["background", "nasa"]


def test_neo_feed_returns_events_for_requested_date(mock_nasa):
    calls, reply = mock_nasa
    reply["data"] = {"near_earth_objects": {"2026-10-22": [{
        "name": "Test asteroid", "estimated_diameter": {"meters": {"estimated_diameter_max": 100}},
        "is_potentially_hazardous_asteroid": False,
        "close_approach_data": [{"close_approach_date": "2026-10-22"}],
    }]}}
    result = nasa.neo_feed("2026-10-22", "2026-10-22")
    assert calls[0].url.path == "/neo/rest/v1/feed"
    assert "2026-10-22" in result and "Test asteroid" in result
    assert "不表示这次接近会发生撞击" in result


@pytest.mark.parametrize("start,end", [("2026-10-22", "2026-10-21"),
                                       ("2026-10-01", "2026-10-08"),
                                       ("today", "tomorrow")])
def test_neo_feed_rejects_invalid_date_budget_before_request(mock_nasa, start, end):
    calls, _ = mock_nasa
    with pytest.raises(ValueError, match="NEO 日期"):
        nasa.neo_feed(start, end)
    assert not calls


def test_neo_feed_rejects_mismatched_event_date(mock_nasa):
    _, reply = mock_nasa
    reply["data"] = {"near_earth_objects": {"2026-10-22": [{
        "name": "Test asteroid", "estimated_diameter": {"meters": {"estimated_diameter_max": 100}},
        "is_potentially_hazardous_asteroid": False,
        "close_approach_data": [{"close_approach_date": "2026-10-21"}],
    }]}}
    with pytest.raises(ValueError, match="日期不一致"):
        nasa.neo_feed("2026-10-22", "2026-10-22")


def test_neo_tool_uses_feed_not_catalogue(monkeypatch):
    calls = []
    monkeypatch.setattr(nasa_tools, "cache_get", lambda _: None)
    monkeypatch.setattr(nasa_tools, "cache_set", lambda *a, **kw: None)
    monkeypatch.setattr(nasa_tools, "neo_browse", lambda *a: pytest.fail("不能用目录冒充接近事件"))
    monkeypatch.setattr(nasa_tools, "neo_feed", lambda *args: calls.append(args) or "接近事件")
    assert nasa_tools.nasa_neo.invoke({"start_date": "2026-10-22"}) == "接近事件"
    assert calls == [("2026-10-22", "2026-10-22", 5)]


def test_neo_uses_the_same_direct_client(mock_nasa):
    calls, reply = mock_nasa
    reply["data"] = {"near_earth_objects": [{
        "name": "Test asteroid", "estimated_diameter": {"meters": {"estimated_diameter_max": 100}},
        "is_potentially_hazardous_asteroid": False,
    }]}
    assert "Test asteroid" in nasa.neo_browse(1)
    assert calls[0].url.path == "/neo/rest/v1/neo/browse"


# ── RSS 后备：API 不可用时真正能拿到内容的路径 ─────────────────────────────

_FEED_HEAD = '<rss version="2.0"><channel>'


def _raising(exc):
    def boom(*args, **kwargs):
        raise exc
    return boom


def _feed_item(title, link, explanation, image="", trailer=""):
    body = (
        "<p>Science APOD Today's APOD Archive Submissions Index Search Calendar RSS</p>"
        "<p>Discover the cosmos! Each day a different image or photograph is featured.</p>"
        f"<p>Explanation: {explanation}</p>"
        "<p>Yesterday's Image APOD Tomorrow's Image</p>"
        + (f'<p><img src="{image}" /></p>' if image else "")
        + trailer
    )
    return (
        "<item>"
        f"<title>{title}</title>"
        f"<link>{link}</link>"
        "<description><![CDATA[The post appeared first on NASA Science.]]></description>"
        f"<content:encoded><![CDATA[{body}]]></content:encoded>"
        "</item>"
    )


def test_apod_uses_rss_feed_when_api_is_unavailable(monkeypatch):
    """API 500 时从 feed 拿到当天条目：标题、日期、说明、图片都要对。"""
    feed = _FEED_HEAD + _feed_item(
        "APOD: 2026 October 22 &#8211; The First Green Star, WD J1330+6435",
        "https://science.nasa.gov/image-article/apod-2026-october-22-the-first-green-star/",
        "Star light, star bright: is there a green star out tonight? All stars appear as points.",
        "https://assets.science.nasa.gov/green_wd.jpg?w=1280&amp;h=1280",
    ) + "</channel></rss>"
    monkeypatch.setattr(nasa, "fetch_html", lambda url, timeout=None: feed)
    monkeypatch.setattr(nasa, "_get_json", _raising(RuntimeError("NASA 接口返回 HTTP 500")))

    text = nasa.apod("2026-10-22")
    assert "标题：The First Green Star, WD J1330+6435" in text
    assert "日期：2026-10-22" in text
    assert "Star light, star bright" in text
    assert "Explanation:" not in text, f"题注前缀没剥掉：{text!r}"
    assert "appeared first on" not in text, f"把 WordPress 自动摘要当说明了：{text!r}"
    assert "green_wd.jpg" in text
    assert "RSS" in text


def test_rss_description_is_not_mistaken_for_explanation(monkeypatch):
    """description 只是「The post ... appeared first on」；说明必须取自正文段落。"""
    feed = _FEED_HEAD + _feed_item(
        "APOD: 2026 October 20 &#8211; An Anticrepuscular Rainbow Fan",
        "https://science.nasa.gov/image-article/apod-2026-october-20-rainbow/",
        "This is an unusual rainbow, appearing only in a sunlit fan.",
        "https://assets.science.nasa.gov/rainbow.jpg?w=2048",
    ) + "</channel></rss>"
    monkeypatch.setattr(nasa, "fetch_html", lambda url, timeout=None: feed)
    monkeypatch.setattr(nasa, "_get_json", _raising(RuntimeError("NASA 接口返回 HTTP 500")))

    text = nasa.apod("2026-10-20")
    assert "This is an unusual rainbow" in text
    assert "Discover the cosmos!" not in text, f"取了页面模板而不是说明：{text!r}"


def test_rss_video_item_is_reported_as_video(monkeypatch):
    feed = _FEED_HEAD + _feed_item(
        "APOD: 2026 October 18 &#8211; Sonified: Eagle Nebula Pillars",
        "https://science.nasa.gov/image-article/apod-2026-october-18-sonified/",
        "Have you ever experienced the Eagle Nebula with your ears?",
        trailer='<p><iframe src="https://www.youtube.com/embed/DzrCEm1ZBRY"></iframe></p>',
    ) + "</channel></rss>"
    monkeypatch.setattr(nasa, "fetch_html", lambda url, timeout=None: feed)
    monkeypatch.setattr(nasa, "_get_json", _raising(RuntimeError("NASA 接口返回 HTTP 500")))

    text = nasa.apod("2026-10-18")
    assert "视频：https://www.youtube.com/embed/DzrCEm1ZBRY" in text
    assert "图片：" not in text


def test_rss_tolerates_malformed_xml_declaration(monkeypatch):
    """真实 feed 的 xmlns 声明缺空格，标准解析器会拒绝；这里必须照常取到条目。"""
    broken = ('<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/"'
              ' xmlns:apod="https://science.nasa.gov/apod/"xmlns:media="http://search.yahoo.com/mrss/">'
              "<channel>")
    feed = broken + _feed_item(
        "APOD: 2026 October 22 &#8211; The First Green Star",
        "https://science.nasa.gov/image-article/apod-2026-october-22-the-first-green-star/",
        "Star light, star bright: is there a green star out tonight?",
        "https://assets.science.nasa.gov/green_wd.jpg?w=1280",
    ) + "</channel></rss>"
    import xml.etree.ElementTree as ET
    with pytest.raises(ET.ParseError):
        ET.fromstring(feed)                      # 先证明这份 feed 确实不合法

    monkeypatch.setattr(nasa, "fetch_html", lambda url, timeout=None: feed)
    monkeypatch.setattr(nasa, "_get_json", _raising(RuntimeError("NASA 接口返回 HTTP 500")))
    assert "The First Green Star" in nasa.apod("2026-10-22")


def test_rss_without_matching_date_is_not_reused(monkeypatch):
    """feed 里没有请求的那天：宁可失败，也不能把别的日期当答案。"""
    feed = _FEED_HEAD + _feed_item(
        "APOD: 2026 October 22 &#8211; The First Green Star",
        "https://science.nasa.gov/image-article/apod-2026-october-22-the-first-green-star/",
        "Star light, star bright: is there a green star out tonight?",
        "https://assets.science.nasa.gov/green_wd.jpg?w=1280",
    ) + "</channel></rss>"
    monkeypatch.setattr(nasa, "fetch_html", lambda url, timeout=None: feed)
    monkeypatch.setattr(nasa, "_get_json", _raising(RuntimeError("NASA 接口返回 HTTP 500")))

    with pytest.raises((ValueError, RuntimeError), match="未取得可核实的 APOD"):
        nasa.apod("2026-10-19")


# ── 启动预热：把 DNS 冷解析的等待挪出首个请求 ─────────────────────────────

def test_warm_sources_resolves_both_apod_hosts(monkeypatch):
    """预热要覆盖 RSS 与 API 两个域名，否则第一次仍可能卡在其中一个。"""
    seen = []
    monkeypatch.setattr(nasa, "public_target", lambda url, timeout=3.0: seen.append(url))
    nasa.warm_sources()
    assert any("science.nasa.gov" in u for u in seen)
    assert any("api.nasa.gov" in u for u in seen)


def test_warm_sources_never_raises_on_dns_failure(monkeypatch):
    """预热是尽力而为：解析失败不能影响启动，真正请求时还有自己的兜底。"""
    def boom(url, timeout=3.0):
        raise OSError("dns 不可用")

    monkeypatch.setattr(nasa, "public_target", boom)
    nasa.warm_sources()      # 不抛即可


# ── 缓存 TTL：跟着更新点走，而不是固定几分钟 ──────────────────────────────

def test_latest_ttl_follows_next_release():
    """当天内容可以缓存到次日更新前，白天不必每 5 分钟重抓一次。"""
    from datetime import datetime, timezone
    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    # 次日 04:00 UTC 还有 16 小时，受 6 小时上限约束
    assert nasa_tools._latest_ttl("日期：2026-10-22", now=now) == 6 * 3600


def test_latest_ttl_stays_short_when_today_not_published():
    """手上是昨天那张图：说明当天还没发布，短缓存继续等。"""
    from datetime import datetime, timezone
    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    assert nasa_tools._latest_ttl("日期：2026-10-21", now=now) == 300


def test_latest_ttl_falls_back_when_date_missing():
    assert nasa_tools._latest_ttl("没有日期字段") == 300
