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


# ── 被拦下的调用不算证据 ───────────────────────────────────────────────────
# 这是安全中间件与证据门控（starforge.evidence）的耦合点：门控只认**有 name 的**
# ToolMessage（视为"该工具真的跑过"）。被拦下的调用没取到任何数据，若被算作证据，
# 模型就能靠"调一个被拦的搜索"来伪造"我有外部依据"。

def test_blocked_message_has_no_name():
    """拦截消息必须不带 name —— name 是"工具真的跑过"的唯一标志。"""
    from starforge.middleware.safety import blocked_message

    msg = blocked_message("URL 指向内网地址 127.0.0.1（SSRF 防护拦截）", "call-1")
    assert msg.name is None, "拦截消息带了 name，会被证据门控误认为生效的工具调用"
    assert "[安全拦截]" in msg.content and "SSRF" in msg.content


def test_blocked_message_is_not_counted_as_evidence():
    """端到端：只有一条被拦的 fetch 时，门控不得把它当证据。

    钉住的是"加 name 以方便日志"这类看似无害的改动 —— 那会让门控失效。
    """
    from starforge.evidence import tool_names_from_messages
    from starforge.middleware.safety import blocked_message

    msg = blocked_message("协议 file:// 被禁止", "call-2")
    assert tool_names_from_messages([msg]) == []
