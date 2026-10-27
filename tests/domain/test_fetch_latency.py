"""抓取的耗时护栏（全部离线，不触网）。"""

import time

import httpx
import pytest

from starforge.config import settings
from starforge.tools import fetch as fetch_mod
from starforge.tools import web_tools
from starforge.tools.contract import is_failure


class _Recorder:
    """替掉 httpx.get，记下传进来的 timeout 对象再决定怎么失败。"""

    def __init__(self, exc: Exception | None = None):
        self.timeout = None
        self.calls = 0
        self._exc = exc

    def __call__(self, url, **kw):
        self.calls += 1
        self.timeout = kw.get("timeout")
        if self._exc is not None:
            raise self._exc
        raise httpx.ConnectTimeout("connect timed out")


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """本地失败备忘录是模块级状态，用例之间必须互不影响。"""
    web_tools._local_dead_hosts.clear()
    # 页面缓存是真实 Redis，可能残留别的用例/探针写过的 URL —— 这里统一让缓存落空，
    # 免得"命中缓存"把"有没有真去抓"这件事掩盖掉（缓存行为见 test_page_cache.py）。
    monkeypatch.setattr(web_tools, "page_get", lambda url: None)

    class Client:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def stream(self, method, url, **kwargs):
            return fetch_mod.httpx.get(url, **kwargs)

    monkeypatch.setattr(fetch_mod.httpx, "Client", lambda **kwargs: Client())
    monkeypatch.setattr(fetch_mod, "public_target",
                        lambda url, timeout=3: (httpx.URL(url), httpx.URL(url).host))

    def _no_cloud(url):
        raise RuntimeError("单测不打真实服务端")

    monkeypatch.setattr(web_tools, "fetch_via_cloud", _no_cloud)
    yield
    web_tools._local_dead_hosts.clear()


# ── 连接阶段单独限时 ──────────────────────────────────────────────────────

def test_connect_timeout_is_much_shorter_than_read(monkeypatch):
    """连接超时必须明显短于读取超时 —— 这是省下那 7 次 SSL 白等的关键。"""
    rec = _Recorder()
    monkeypatch.setattr(fetch_mod.httpx, "get", rec)
    with pytest.raises(Exception):
        fetch_mod.fetch_text("https://example.com")

    t = rec.timeout
    assert isinstance(t, httpx.Timeout), t
    assert t.connect == settings.fetch_connect_timeout, t.connect
    assert 0 < t.read <= settings.fetch_timeout, t.read
    assert t.connect < t.read, "连接超时不该等于或大于读取超时"


def test_explicit_timeout_still_bounds_both(monkeypatch):
    """显式传的 timeout 是**整体**上限，连接段不许超过它（否则调用方的意图被绕过）。"""
    rec = _Recorder()
    monkeypatch.setattr(fetch_mod.httpx, "get", rec)
    with pytest.raises(Exception):
        fetch_mod.fetch_text("https://example.com", timeout=1.0)
    assert rec.timeout.connect <= 1.0, rec.timeout
    assert 0 < rec.timeout.read <= 1.0, rec.timeout


# ── 服务端兜底：本地连不上时改走另一条网络路径 ────────────────────────────

def test_local_failure_falls_back_to_cloud(monkeypatch):
    """本地抓不动 → 走服务端，并把正文交出去。"""
    monkeypatch.setattr(fetch_mod.httpx, "get", _Recorder())      # 本地必失败
    monkeypatch.setattr(web_tools, "fetch_via_cloud", lambda url: "服务端抓到的正文")
    out = web_tools.fetch_web_page.invoke({"url": "https://en.wikipedia.org/wiki/K2-18b"})
    # 成功返回值带不可信标签包裹（间接注入防护），所以是"包含原文"而非"等于原文"
    assert "服务端抓到的正文" in out and out.startswith("<untrusted_data"), out


def test_cloud_failure_reports_failure_not_crash(monkeypatch):
    """两层都失败 → 返回失败契约（而不是抛异常），模型才知道该改用搜索摘要。"""
    monkeypatch.setattr(fetch_mod.httpx, "get", _Recorder())
    monkeypatch.setattr(web_tools, "fetch_via_cloud",
                        lambda url: (_ for _ in ()).throw(RuntimeError("服务端也挂了")))
    out = web_tools.fetch_web_page.invoke({"url": "https://example.com/x"})
    assert is_failure(out), out


def test_local_success_never_calls_cloud(monkeypatch):
    """本地成功就绝不调服务端 —— 服务端要花钱、也更慢。"""
    def _boom(url):
        raise AssertionError("本地成功时不该走服务端")

    monkeypatch.setattr(web_tools, "fetch_text", lambda url: "本地正文")
    monkeypatch.setattr(web_tools, "fetch_via_cloud", _boom)
    out = web_tools.fetch_web_page.invoke({"url": "https://ok.example"})
    assert "本地正文" in out and out.startswith("<untrusted_data"), out


def test_dead_host_skips_local_on_next_call(monkeypatch):
    """本地连不上的主机，**下一次直接走服务端**，不再白等那几秒。"""
    rec = _Recorder()
    monkeypatch.setattr(fetch_mod.httpx, "get", rec)
    monkeypatch.setattr(web_tools, "fetch_via_cloud", lambda url: "服务端正文")

    web_tools.fetch_web_page.invoke({"url": "https://en.wikipedia.org/wiki/K2-18b"})
    assert rec.calls == 1
    # 同一主机的**另一个**地址：应跳过本地、直接服务端
    out = web_tools.fetch_web_page.invoke({"url": "https://en.wikipedia.org/wiki/Fast_radio_burst"})
    assert "服务端正文" in out and out.startswith("<untrusted_data"), out
    assert rec.calls == 1, "已知连不上的主机又被真试了一次"


def test_http_error_does_not_mark_host_dead(monkeypatch):
    """**连上了但那个地址不行**（403/404）→ 不算主机不可达，下次仍试本地。"""
    def _403(url, **kw):
        raise httpx.HTTPStatusError("403 Forbidden", request=None, response=None)

    monkeypatch.setattr(fetch_mod.httpx, "get", _403)
    monkeypatch.setattr(web_tools, "fetch_via_cloud", lambda url: "服务端正文")
    web_tools.fetch_web_page.invoke({"url": "https://baike.baidu.com/item/x"})
    assert web_tools._local_dead_hosts == {}, web_tools._local_dead_hosts


def test_dead_host_memo_expires(monkeypatch):
    """备忘录会过期 —— 一次网络抖动不该让某个主机长期绕道服务端。"""
    rec = _Recorder()
    monkeypatch.setattr(fetch_mod.httpx, "get", rec)
    monkeypatch.setattr(web_tools, "fetch_via_cloud", lambda url: "服务端正文")
    web_tools.fetch_web_page.invoke({"url": "https://example.com/a"})
    assert rec.calls == 1

    web_tools._local_dead_hosts["example.com"] = time.monotonic() - 1   # 手动置为已过期
    web_tools.fetch_web_page.invoke({"url": "https://example.com/a"})
    assert rec.calls == 2, "过期后应重新试本地"


def test_different_hosts_are_independent(monkeypatch):
    """一个主机连不上，不能连累别的主机。"""
    rec = _Recorder()
    monkeypatch.setattr(fetch_mod.httpx, "get", rec)
    monkeypatch.setattr(web_tools, "fetch_via_cloud", lambda url: "服务端正文")
    web_tools.fetch_web_page.invoke({"url": "https://bad.example"})
    web_tools.fetch_web_page.invoke({"url": "https://other.example"})
    assert rec.calls == 2, "另一个主机被误判成连不上"


# ── DNS 预算与总预算：两个容易被混为一谈的边界 ─────────────────────────────

def test_dns_lookup_has_its_own_budget(monkeypatch):
    """DNS 解析预算独立于连接超时。

    实测 `science.nasa.gov` 冷缓存首次解析要 7.5 秒；若沿用 3 秒的连接超时，
    「解析慢」会被判成「DNS 超时」，APOD 的 RSS 后备直接不可用。
    """
    seen = {}

    def fake_target(url, timeout=3.0):
        seen["dns"] = timeout
        raise httpx.ConnectTimeout("停在解析之后")

    monkeypatch.setattr(fetch_mod, "public_target", fake_target)
    monkeypatch.setattr(settings, "fetch_connect_timeout", 2.0)
    monkeypatch.setattr(settings, "fetch_dns_timeout", 9.5)

    with pytest.raises(httpx.ConnectTimeout):
        fetch_mod.fetch_html("https://example.com/x", timeout=10.0)
    assert seen["dns"] == pytest.approx(9.5)


def test_exhausted_budget_fails_before_touching_dns(monkeypatch):
    """预算用尽要报「超过总时间预算」，不能报「DNS 解析超时」。

    旧写法先按 `max(0.01, 剩余)` 去解析 DNS，必然超时，于是每条失败日志都指向
    DNS，把排查方向带偏了一次。
    """
    def never(*args, **kwargs):
        raise AssertionError("预算已耗尽，不该再解析 DNS")

    monkeypatch.setattr(fetch_mod, "public_target", never)
    with pytest.raises(httpx.ReadTimeout, match="超过总时间预算"):
        fetch_mod.fetch_html("https://example.com/x", timeout=0)
