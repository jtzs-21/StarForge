"""工具失败契约（离线：桩掉 provider / 网络层，不联网、不调 LLM）。"""

import pytest
from starforge.tools.contract import FAILURE_PREFIX, is_failure, tool_failure
from starforge.tools.search import SearchResult

# ── 契约本身 ───────────────────────────────────────────────────────────────

def test_tool_failure_shape():
    text = tool_failure("搜索", RuntimeError("连接超时"), "请基于已知知识回答，不要编造。")
    assert text.startswith(FAILURE_PREFIX)
    assert "搜索失败" in text and "连接超时" in text
    assert "请基于已知知识回答，不要编造。" in text     # 给模型的建议要保留

def test_tool_failure_without_hint():
    text = tool_failure("抓取", "403")
    assert text == f"{FAILURE_PREFIX}抓取失败：403"

def test_tool_failure_handles_empty_exception():
    """空异常消息不能让结果退化成"…失败：。"这种没法读的句子。"""
    assert "未知错误" in tool_failure("搜索", "")

def test_is_failure_only_at_start():
    assert is_failure(f"{FAILURE_PREFIX}搜索失败：x") is True
    assert is_failure(f"  {FAILURE_PREFIX}搜索失败：x") is True   # 容忍前导空白
    assert is_failure("正文里提到【工具失败】") is False
    assert is_failure("正常的搜索结果") is False
    assert is_failure("") is False
    assert is_failure(None) is False

# ── 每个工具在失败时真的返回哨兵 ───────────────────────────────────────────

def test_search_web_returns_sentinel_on_failure(monkeypatch):
    import starforge.tools.web_tools as W

    class Boom:
        def __init__(self, *a, **kw):
            pass

        def search(self, *a, **kw):
            raise RuntimeError("所有 provider 均失败")

    monkeypatch.setattr(W, "FallbackProvider", Boom)
    monkeypatch.setattr(W, "semantic_get", lambda q: None)   # 确保不走缓存
    out = W.search_web.invoke({"query": "木星大红斑"})
    assert is_failure(out), f"搜索失败未返回哨兵: {out!r}"

def test_fetch_web_page_returns_sentinel_on_failure(monkeypatch):
    """**两层都失败**才返回哨兵 —— 本地与服务端都要打断。"""
    import starforge.tools.web_tools as W

    def boom(*a, **kw):
        raise RuntimeError("403 Forbidden")

    monkeypatch.setattr(W, "fetch_text", boom)
    monkeypatch.setattr(W, "fetch_via_cloud", boom)
    out = W.fetch_web_page.invoke({"url": "https://example.com"})
    assert is_failure(out), f"抓取失败未返回哨兵: {out!r}"

def test_fetch_reports_the_local_error_not_our_billing_problem(monkeypatch):
    """两层都失败时，报给模型的是**本地**那个错误。"""
    import starforge.tools.web_tools as W

    monkeypatch.setattr(W, "fetch_text", lambda url: (_ for _ in ()).throw(
        RuntimeError("403 Forbidden for url 'https://example.com'")))
    monkeypatch.setattr(W, "fetch_via_cloud", lambda url: (_ for _ in ()).throw(
        RuntimeError("Payment Required: Insufficient credits to perform this request")))
    W._cloud_dead_until = 0.0        # 熔断状态是全局的，测试之间不许互相影响

    out = W.fetch_web_page.invoke({"url": "https://example.com"})
    assert is_failure(out), out
    assert "403 Forbidden" in out, f"没报本地那个错误: {out!r}"
    assert "Payment Required" not in out, f"把我们的账单问题报给模型了: {out!r}"
    assert "credits" not in out, f"把我们的账单问题报给模型了: {out!r}"


def test_cloud_fetch_is_skipped_after_a_quota_error(monkeypatch):
    # 页面缓存是真实 Redis，别的用例可能写过同 URL —— 统一落空，免得命中缓存
    # 导致根本没去抓（缓存行为见 test_page_cache.py）。
    monkeypatch.setattr("starforge.tools.web_tools.page_get", lambda url: None)
    """服务端额度用尽 → **整条跳过**，后续 URL 不再白撞。"""
    import starforge.tools.web_tools as W

    calls: list[str] = []

    def local_boom(url):
        raise RuntimeError("connect timed out")

    def cloud_boom(url):
        calls.append(url)
        raise RuntimeError("Payment Required: Insufficient credits")

    monkeypatch.setattr(W, "fetch_text", local_boom)
    monkeypatch.setattr(W, "fetch_via_cloud", cloud_boom)
    W._cloud_dead_until = 0.0

    W.fetch_web_page.invoke({"url": "https://a.example/1"})
    assert calls == ["https://a.example/1"], calls      # 第一次照常尝试

    # 换个**主机**再问：额度是账号级的，不该因为换了站点就重新撞一次
    out = W.fetch_web_page.invoke({"url": "https://b.example/2"})
    assert calls == ["https://a.example/1"], f"额度用尽后仍在打服务端: {calls}"
    assert is_failure(out), out
    assert "connect timed out" in out, f"熔断后没把本地错误报出来: {out!r}"

    W._cloud_dead_until = 0.0        # 别把熔断状态漏给别的测试


def test_a_normal_cloud_failure_does_not_trip_the_breaker(monkeypatch):
    monkeypatch.setattr("starforge.tools.web_tools.page_get", lambda url: None)
    """服务端**抓不到这个 URL**（不是没额度）不该熔断 —— 换一个 URL 它可能就抓到了。"""
    import starforge.tools.web_tools as W

    calls: list[str] = []

    def cloud_boom(url):
        calls.append(url)
        raise RuntimeError("Failed to scrape: 404")

    monkeypatch.setattr(W, "fetch_text", lambda url: (_ for _ in ()).throw(RuntimeError("404")))
    monkeypatch.setattr(W, "fetch_via_cloud", cloud_boom)
    W._cloud_dead_until = 0.0

    W.fetch_web_page.invoke({"url": "https://a.example/1"})
    W.fetch_web_page.invoke({"url": "https://a.example/2"})
    assert calls == ["https://a.example/1", "https://a.example/2"], \
        f"普通失败被误判成额度用尽、把服务端熔断了: {calls}"


def test_observe_sky_returns_sentinel_on_failure(monkeypatch, redis_cache):
    from starforge.sources.sky_resolver import Target
    import starforge.tools.observe_tools as O

    monkeypatch.setattr(O, "resolve", lambda name: Target("planet", name, "earth", "地球", ""))
    out = O.observe_sky.invoke({"target": "地球", "location": "上海"})
    assert is_failure(out), f"观测失败未返回哨兵: {out!r}"
    assert "地球本身" in out

@pytest.mark.parametrize("name", ["nasa_apod", "nasa_neo"])
def test_nasa_tools_return_sentinel_on_failure(monkeypatch, name):
    """工具必须自己兜住异常并返回哨兵（冒到 LangChain 的错误文本 is_failure 认不出）。"""
    import starforge.tools.nasa_tools as N

    def boom(*a, **kw):
        raise RuntimeError("HTTP 503")

    monkeypatch.setattr(N, "apod", boom)
    monkeypatch.setattr(N, "neo_browse", boom)
    monkeypatch.setattr(N, "neo_feed", boom)
    monkeypatch.setattr(N, "cache_get", lambda k: None)
    tool = {"nasa_apod": N.nasa_apod, "nasa_neo": N.nasa_neo}[name]
    out = tool.invoke({})
    assert is_failure(out), f"{name} 失败未返回哨兵: {out!r}"

# ── 成功路径不能被误判 ─────────────────────────────────────────────────────

def test_search_web_success_is_not_failure(monkeypatch):
    import starforge.tools.web_tools as W

    class Ok:
        def __init__(self, *a, **kw):
            pass

        def search(self, *a, **kw):
            return [SearchResult(url="https://a.example", title="标题", content="摘要")]

    monkeypatch.setattr(W, "FallbackProvider", Ok)
    monkeypatch.setattr(W, "semantic_get", lambda q: None)
    monkeypatch.setattr(W, "semantic_set", lambda *a, **kw: None)
    out = W.search_web.invoke({"query": "木星大红斑"})
    assert not is_failure(out), f"成功的搜索被判为失败: {out!r}"
    assert "https://a.example" in out

def test_nasa_apod_success_is_not_failure(monkeypatch):
    import starforge.tools.nasa_tools as N

    monkeypatch.setattr(N, "apod", lambda date="": "标题：木星\n图片：https://nasa.gov/x.jpg")
    monkeypatch.setattr(N, "cache_get", lambda k: None)
    monkeypatch.setattr(N, "cache_set", lambda *a, **kw: None)
    out = N.nasa_apod.invoke({})
    assert not is_failure(out)
