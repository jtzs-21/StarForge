"""页面内容缓存：搜索带回的正文按 URL 存，抓取先查它（全部离线）。"""

import pytest

import starforge.core.cache as C
from starforge.tools import web_tools as W


from tests.redis_fakes import FakeRedis as _FakeRedis


@pytest.fixture
def redis(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(C, "_get_redis", lambda: fake)
    return fake


# ── 缓存本身 ──────────────────────────────────────────────────────────────

def test_a_page_round_trips_by_url(redis):
    C.page_set("https://a.example/x", "正文内容", "fetch")

    hit = C.page_get("https://a.example/x")

    assert hit["text"] == "正文内容"
    assert hit["source"] == "fetch"
    assert hit["chars"] == 4
    assert redis.set_calls[0][1] == C.PAGE_TTL, "没带过期时间，缓存会永久堆积"


def test_different_urls_do_not_collide(redis):
    C.page_set("https://a.example/1", "甲", "search")
    C.page_set("https://b.example/2", "乙", "search")

    assert C.page_get("https://a.example/1")["text"] == "甲"
    assert C.page_get("https://b.example/2")["text"] == "乙"


def test_empty_url_or_text_is_ignored(redis):
    C.page_set("", "正文", "fetch")
    C.page_set("https://a.example/x", "", "fetch")
    assert redis.data == {}


def test_a_missing_page_returns_none(redis):
    assert C.page_get("https://never.example/x") is None


# ── 搜索写入 ──────────────────────────────────────────────────────────────

class _Result:
    def __init__(self, url, content, title="标题"):
        self.url, self.content, self.title = url, content, title


def test_search_caches_each_result_by_url(monkeypatch):
    """DeepSeek 搜索自带正文 —— 按 URL 存一份，后续抓同一链接就不用再走网络。"""
    written: list[tuple[str, str]] = []
    monkeypatch.setattr(W, "page_set_many", lambda pages: written.extend((url, src) for url, text, src in pages))
    monkeypatch.setattr(W, "semantic_get", lambda q: None)
    monkeypatch.setattr(W, "semantic_set", lambda *a, **kw: None)
    monkeypatch.setattr(W, "_provider", lambda builder, key: type(
        "P", (), {"search": lambda self, *a, **kw: [
            _Result("https://a.example/1", "长" * 300),
            _Result("https://b.example/2", "短"),
        ]})())

    class _Settings:
        deepseek_api_key = "k"
        firecrawl_api_key = ""
        tavily_api_key = ""
        bocha_api_key = ""

    monkeypatch.setattr(W, "settings", _Settings())

    W.search_web.func("木星大红斑")

    assert written == [("https://a.example/1", "search")], written


# ── 抓取读缓存 ────────────────────────────────────────────────────────────

def test_fetch_returns_cached_full_text_without_network(monkeypatch):
    monkeypatch.setattr(W, "page_get", lambda url: {
        "text": "缓存的全文", "source": "fetch", "chars": 5})
    called = []
    monkeypatch.setattr(W, "fetch_text", lambda url: called.append(url) or "网络内容")

    out = W.fetch_web_page.func("https://a.example/1")

    assert "缓存的全文" in out
    assert not called, "有全文缓存还去抓了"


def test_fetch_writes_the_full_text_after_fetching(monkeypatch, redis):
    monkeypatch.setattr(W, "_local_dead_hosts", {})
    monkeypatch.setattr(W, "fetch_text", lambda url: "抓到的全文")

    W.fetch_web_page.func("https://a.example/2")

    hit = C.page_get("https://a.example/2")
    assert hit["text"] == "抓到的全文" and hit["source"] == "fetch"


def test_fetch_falls_back_to_the_search_snippet_when_it_fails(monkeypatch):
    """抓不到时退回搜索带回来的那一段 —— 那是真内容，比"改用摘要"强。"""
    monkeypatch.setattr(W, "page_get", lambda url: {
        "text": "搜索带回的节选", "source": "search", "chars": 8})
    monkeypatch.setattr(W, "_local_dead_hosts", {})

    def boom(url):
        raise RuntimeError("抓取失败")

    monkeypatch.setattr(W, "fetch_text", boom)
    monkeypatch.setattr(W, "_cloud_is_dead", lambda: True)

    out = W.fetch_web_page.func("https://a.example/3")

    assert "搜索带回的节选" in out, out
    assert not out.startswith("[工具失败]"), out


def test_fetch_reuses_the_body_the_search_already_brought_back(monkeypatch):
    """搜索已带回的正文（source="search"）必须直接复用，不许再真抓一遍。

    DeepSeek 搜索一次就带正文，这条链接的内容已经拿到了 —— 再抓是白花 5~8 秒。
    实测专家在"数据不够"时会调 fetch，这时命中缓存就该立刻返回。
    """
    import starforge.tools.web_tools as W

    # 用**内存缓存**：写真 Redis 会污染别的用例（同 URL 命中缓存 → 根本没去抓）
    store = {"https://a.example/1": {"text": "搜索带回来的正文" * 20,
                                     "source": "search", "chars": 400}}
    monkeypatch.setattr(W, "page_get", lambda url: store.get(url))
    monkeypatch.setattr(W, "page_set", lambda *a, **kw: None)
    monkeypatch.setattr(W, "fetch_text",
                        lambda url: pytest.fail("不该真抓 —— 搜索正文已在缓存里"))
    monkeypatch.setattr(W, "fetch_via_cloud",
                        lambda url: pytest.fail("不该走云端抓取"))

    out = W.fetch_web_page.func("https://a.example/1")

    assert "搜索带回来的正文" in out, out[:80]


def test_repeated_cloud_fetch_reuses_the_successful_body(redis, monkeypatch):
    """同一链接重复读取，云端成功结果也应复用，且正文及安全包装一致。"""
    import httpx

    calls = []
    url = "https://cloud-cache.example/article"
    monkeypatch.setattr(W, "_local_dead_hosts", {})
    monkeypatch.setattr(W, "_cloud_is_dead", lambda: False)

    def local_failure(url):
        raise httpx.ConnectError("synthetic local failure")

    def cloud(url):
        calls.append(url)
        return "同一篇网页的完整正文"

    monkeypatch.setattr(W, "fetch_text", local_failure)
    monkeypatch.setattr(W, "fetch_via_cloud", cloud)
    first = W.fetch_web_page.func(url)
    second = W.fetch_web_page.func(url)
    for result in (first, second):
        assert "同一篇网页的完整正文" in result and result.startswith("<untrusted_data")
    assert calls == [url], f"重复读取触发了 {len(calls)} 次云抓取"
    assert C.page_get(url)["source"] == "fetch"
    assert C.page_get(url)["text"] == "同一篇网页的完整正文"


def test_search_excerpt_never_overwrites_fetched_body(redis):
    url = "https://a.example/full"
    C.page_set(url, "完整正文", "fetch")
    C.page_set(url, "搜索节选", "search")
    assert C.page_get(url)["text"] == "完整正文"


def test_pages_are_written_in_bounded_batches(redis):
    C.page_set_many((f"https://a.example/{i}", "正文", "search") for i in range(300))
    assert len(redis.data) == 300 and len(redis.batches) == 3
    assert max(redis.batches) <= C._BATCH_SIZE
