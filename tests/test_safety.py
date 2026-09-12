"""safety 中间件的 URL 安全检查：协议白名单 + SSRF（内网/本机）防护。

StarForge 靠它拦 fetch_web_page 的违规 URL。必须锁住，防止未来改白名单/内网判断时
把危险 URL 放进来（SSRF 风险）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.middleware.safety import _check_url, _is_internal_host


def test_public_http_ok():
    assert _check_url("https://www.nasa.gov/news") is None
    assert _check_url("http://example.com/a") is None


def test_blocked_protocol():
    for scheme in ("file", "ftp", "javascript", "data", "gopher", "dict"):
        assert _check_url(f"{scheme}://x") is not None, f"{scheme} 应被拦"


def test_not_allowlisted_protocol():
    assert _check_url("ws://example.com") is not None
    assert _check_url("mailto:a@b.com") is not None


def test_no_scheme():
    assert _check_url("example.com/news") is not None


def test_ssrf_localhost_and_ip():
    for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "10.0.0.5", "192.168.1.1"):
        url = f"http://{host}/admin"
        assert _check_url(url) is not None, f"{host} 应被 SSRF 拦截"


def test_ssrf_metadata_and_docker():
    for host in ("metadata.google.internal", "host.docker.internal"):
        assert _check_url(f"http://{host}/") is not None
    assert _check_url("http://internal.host/x") is not None  # .internal 后缀


def test_internal_host_helper():
    assert _is_internal_host("localhost") is True
    assert _is_internal_host("8.8.8.8") is False
    assert _is_internal_host("not-an-ip") is False


# ── 被拦下的调用不带 name ──────────────────────────────────────────────────
# **2026-09-12**：这条原先记的是"证据门控只认有 name 的 ToolMessage，被拦的调用
# 若带上 name 就会被算作证据"。证据门控已删除，那条端到端断言（
# `test_blocked_message_is_not_counted_as_evidence`）随之删掉。
# 但"拦截消息不带 name"仍然要守 —— 它是"这条消息不代表工具真的跑过"的标志，
# 换任何消费者都成立。

def test_blocked_message_has_no_name():
    """拦截消息必须不带 name —— name 是"工具真的跑过"的唯一标志。"""
    from starforge.middleware.safety import blocked_message

    msg = blocked_message("URL 指向内网地址 127.0.0.1（SSRF 防护拦截）", "call-1")
    assert msg.name is None, "拦截消息带了 name，会被误认为生效的工具调用"
    assert "[安全拦截]" in msg.content and "SSRF" in msg.content
