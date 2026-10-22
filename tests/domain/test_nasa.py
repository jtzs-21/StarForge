"""NASA 请求与响应边界的离线测试。"""

import json

import httpx
import pytest

from starforge.config import settings
from starforge.sources import nasa
from starforge.tools import nasa_tools
from starforge.tools.contract import is_failure


@pytest.fixture
def mock_nasa(monkeypatch):
    calls = []
    reply = {"status": 200, "data": {
        "title": "木星", "date": "2026-10-22", "explanation": "木星的观测影像。",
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


def test_apod_image_includes_real_date_media_and_source(mock_nasa):
    calls, _ = mock_nasa
    text = nasa.apod("2026-10-22")
    assert "标题：木星" in text
    assert "日期：2026-10-22" in text
    assert "图片：https://apod.nasa.gov/apod/image/jupiter.jpg" in text
    assert "来源：https://apod.nasa.gov/apod/ap261022.html" in text
    assert calls[0].url.params["date"] == "2026-10-22"


def test_apod_video_is_not_reported_as_an_image(mock_nasa):
    _, reply = mock_nasa
    reply["data"].update(media_type="video", url="https://www.youtube.com/embed/example")
    text = nasa.apod("2026-10-22")
    assert "视频：https://www.youtube.com/embed/example" in text
    assert "图片：" not in text


@pytest.mark.parametrize("field,value", [
    ("title", " "), ("explanation", None), ("date", "not-a-date"),
    ("date", 0), ("date", "20261022"), ("date", "1995-06-15"),
    ("media_type", "html"), ("url", "javascript:alert(1)"),
    ("url", "https://user:password@example.com/image.jpg"),
])
def test_apod_rejects_invalid_fields(mock_nasa, field, value):
    _, reply = mock_nasa
    reply["data"][field] = value
    with pytest.raises(ValueError, match="数据不完整或格式无效"):
        nasa.apod("2026-10-22")


@pytest.mark.parametrize("data", [None, [], {}, {"error": {"message": "upstream error"}},
                                 {"url": "https://www.nasa.gov/logo.png"}])
def test_apod_rejects_error_objects_and_placeholder_only_responses(mock_nasa, data):
    _, reply = mock_nasa
    reply["data"] = data
    with pytest.raises(ValueError, match="数据不完整或格式无效"):
        nasa.apod("2026-10-22")


def test_json_null_reaches_structure_validation(mock_nasa):
    _, reply = mock_nasa
    reply["data"] = None
    assert nasa._get_json("/planetary/apod", {}) is None
    with pytest.raises(ValueError, match="数据不完整或格式无效"):
        nasa.apod("2026-10-22")


def test_empty_response_is_a_json_parsing_failure(mock_nasa):
    _, reply = mock_nasa
    reply["body"] = ""
    with pytest.raises(ValueError, match="未返回有效 JSON"):
        nasa.apod("2026-10-22")


@pytest.mark.parametrize("title", ["NASA Science", " nasa   SCIENCE ", "Science@NASA"])
def test_generic_site_title_is_not_daily_astronomy_content(mock_nasa, title):
    _, reply = mock_nasa
    reply["data"]["title"] = title
    with pytest.raises(ValueError, match="疑似站点模板或占位内容"):
        nasa.apod("2026-10-22")


def test_page_boilerplate_is_not_an_apod_explanation(mock_nasa):
    _, reply = mock_nasa
    reply["data"]["explanation"] = (
        "  Discover the cosmos!\nEach day a different image or photograph of our fascinating universe..."
    )
    with pytest.raises(ValueError, match="疑似站点模板或占位内容"):
        nasa.apod("2026-10-22")


@pytest.mark.parametrize("url", [
    "https://www.nasa.gov/wp-content/themes/nasa/assets/images/nasa-logo.svg",
    "https://science.nasa.gov/assets/nasa-logo.png?version=2",
    "https://nasa.gov/assets/%6easa-logo.svg",
])
def test_known_site_logo_is_rejected_even_with_complete_fields(mock_nasa, url):
    _, reply = mock_nasa
    reply["data"]["url"] = url
    with pytest.raises(ValueError, match="疑似站点模板或占位内容"):
        nasa.apod("2026-10-22")


def test_valid_image_without_hdurl_and_template_quote_still_passes(mock_nasa):
    _, reply = mock_nasa
    reply["data"]["explanation"] = 'The observatory invites visitors to "Discover the cosmos!" in this image.'
    assert "hdurl" not in reply["data"] and "thumbnail_url" not in reply["data"]
    assert "标题：木星" in nasa.apod("2026-10-22")


def test_generic_title_across_multiple_dates_is_never_cached(mock_nasa, monkeypatch):
    _, reply = mock_nasa
    writes = []
    monkeypatch.setattr(nasa_tools, "cache_get", lambda _: None)
    monkeypatch.setattr(nasa_tools, "cache_set", lambda *a, **kw: writes.append(a))
    reply["data"].update(title="NASA Science", explanation="同一段被错误复用的说明")
    for date in ("2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22"):
        reply["data"]["date"] = date
        result = nasa_tools.nasa_apod.invoke({"date": date})
        assert is_failure(result)
        assert "无法核实该日期" in result
    assert writes == []
    reply["data"]["title"] = "木星"
    assert not is_failure(nasa_tools.nasa_apod.invoke({"date": "2026-10-22"}))
    assert len(writes) == 1


def test_pre_validation_cache_namespace_is_not_reused(mock_nasa, monkeypatch):
    old = {"nasa:apod:v3:2026-10-22": "标题：NASA Science"}
    monkeypatch.setattr(nasa_tools, "cache_get", old.get)
    monkeypatch.setattr(nasa_tools, "cache_set", lambda *a, **kw: None)
    result = nasa_tools.nasa_apod.invoke({"date": "2026-10-22"})
    assert "标题：木星" in result
    assert "NASA Science" not in result


def test_apod_rejects_mismatched_response_date(mock_nasa):
    _, reply = mock_nasa
    reply["data"]["date"] = "2026-10-21"
    with pytest.raises(ValueError, match="日期与请求日期不一致"):
        nasa.apod("2026-10-22")


@pytest.mark.parametrize("date", ["20261022", "2026-02-30", "1995-06-15", "tomorrow"])
def test_invalid_apod_query_is_rejected_before_network(mock_nasa, date):
    calls, _ = mock_nasa
    with pytest.raises(ValueError, match="APOD 日期须为"):
        nasa.apod(date)
    assert calls == []


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_do_not_expose_api_key(mock_nasa, status):
    _, reply = mock_nasa
    reply["status"] = status
    with pytest.raises(RuntimeError, match=f"HTTP {status}") as caught:
        nasa.apod("2026-10-22")
    assert "private-nasa-test-key" not in str(caught.value)
    assert "api_key" not in str(caught.value)


def test_non_json_response_is_not_a_valid_apod(mock_nasa):
    _, reply = mock_nasa
    reply["body"] = "<html>proxy error</html>"
    with pytest.raises(ValueError, match="未返回有效 JSON"):
        nasa.apod("2026-10-22")


def test_transport_errors_are_sanitized(monkeypatch):
    class Client:
        def get(self, *args, **kwargs):
            raise httpx.ConnectError("failed https://api.nasa.gov/?api_key=private-key")
    monkeypatch.setattr(nasa, "_client", lambda: Client())
    with pytest.raises(RuntimeError, match="连接失败或超时") as caught:
        nasa.apod("2026-10-22")
    assert "private-key" not in str(caught.value)


def test_bad_response_is_not_cached_and_next_attempt_can_succeed(mock_nasa, monkeypatch):
    _, reply = mock_nasa
    writes = []
    reads = []
    monkeypatch.setattr(nasa_tools, "cache_get", lambda key: reads.append(key) or None)
    monkeypatch.setattr(nasa_tools, "cache_set", lambda *args, **kwargs: writes.append(args))
    valid = reply["data"]
    reply["data"] = {"error": "temporary"}
    result = nasa_tools.nasa_apod.invoke({"date": "2026-10-22"})
    assert is_failure(result)
    assert writes == []
    reply["data"] = valid
    assert not is_failure(nasa_tools.nasa_apod.invoke({"date": "2026-10-22"}))
    assert writes[0][0] == "nasa:apod:v4:2026-10-22"
    assert reads == ["nasa:apod:v4:2026-10-22"] * 2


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
