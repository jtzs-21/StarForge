"""safety 中间件的 URL 安全检查：协议白名单 + SSRF（内网/本机）防护。

StarForge 靠它拦 fetch_web_page 的违规 URL —— 白名单或内网判断一旦改松，危险 URL
就进来了（SSRF 风险）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.middleware.safety import _check_url, _is_internal_host  # noqa: E402


# 协议白名单：只放行 http/https，其余（含无 scheme）一律拦下。
# 合成一条而不是拆成四条 —— 走的都是 `_check_url` 这一条路径，只是字面量不同。
# 也**不用 parametrize**：那会把每个字面量展开成一条独立用例，条目反而更多；
# 循环的形式与文件里原有写法一致，且失败信息里带着违规的 URL。
def test_url_scheme_whitelist():
    for url in ("https://www.nasa.gov/news", "http://example.com/a"):
        assert _check_url(url) is None, f"{url} 应放行"
    for url in ("file://x", "ftp://x", "javascript://x", "data://x", "gopher://x",
                "dict://x", "ws://example.com", "mailto:a@b.com",
                "example.com/news"):                      # 最后一条：无 scheme
        assert _check_url(url) is not None, f"{url} 应被拦"


# SSRF：本机 / 内网 / 云元数据地址一律拦下。
def test_ssrf_hosts_are_blocked():
    for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "10.0.0.5",
                 "192.168.1.1", "metadata.google.internal", "host.docker.internal",
                 "internal.host"):                        # 最后一条：.internal 后缀
        assert _check_url(f"http://{host}/admin") is not None, f"{host} 应被 SSRF 拦截"


def test_internal_host_helper():
    assert _is_internal_host("localhost") is True
    assert _is_internal_host("8.8.8.8") is False
    assert _is_internal_host("not-an-ip") is False


# 被拦下的调用不带 name —— name 是"这条消息不代表工具真的跑过"的标志，换任何消费者都成立。

def test_blocked_message_has_no_name():
    """拦截消息必须不带 name —— name 是"工具真的跑过"的唯一标志。"""
    from starforge.middleware.safety import blocked_message

    msg = blocked_message("URL 指向内网地址 127.0.0.1（SSRF 防护拦截）", "call-1")
    assert msg.name is None, "拦截消息带了 name，会被误认为生效的工具调用"
    assert "[安全拦截]" in msg.content and "SSRF" in msg.content
