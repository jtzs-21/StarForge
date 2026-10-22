"""受地址、跳转、体积与时间预算约束的网页抓取。"""

import ipaddress
import logging
import socket
import time
from concurrent.futures import TimeoutError as FutureTimeout
from starforge.core.executor import BoundedExecutor, BusyExecutor

import httpx
import trafilatura

from starforge.config import settings
from starforge.middleware.safety import _check_url

logger = logging.getLogger(__name__)
MAX_PAGE_BYTES = 2_000_000
MAX_TEXT_CHARS = 24000
MAX_REDIRECTS = 5
_dns_pool = BoundedExecutor(2, name="fetch-dns")


class FetchedHTML(str):
    """保留重定向后的实际 URL，同时兼容现有字符串处理。"""

    source_url: str

    def __new__(cls, text: str, source_url: str):
        value = super().__new__(cls, text)
        value.source_url = source_url
        return value


class DNSBusy(httpx.ConnectTimeout):
    """DNS 容量不足，不代表目标主机不可达。"""


class UnsafeURL(ValueError):
    """URL 或其解析目标不允许访问。"""


def public_target(url: str, timeout: float = 3.0) -> tuple[httpx.URL, str]:
    """校验所有解析地址并返回固定连接 IP 与原 Host。"""
    reason = _check_url(url)
    if reason:
        raise UnsafeURL(reason)
    parsed = httpx.URL(url)
    if parsed.username or parsed.password:
        raise UnsafeURL("URL 不允许包含用户凭据")
    try:
        lookup = _dns_pool.submit(socket.getaddrinfo, parsed.host,
                                  parsed.port or (443 if parsed.scheme == 'https' else 80),
                                  type=socket.SOCK_STREAM)
    except BusyExecutor:
        raise DNSBusy("DNS 查询容量已满，请稍后重试") from None
    try:
        addresses = lookup.result(timeout=max(0.01, timeout))
    except FutureTimeout:
        lookup.cancel()
        raise httpx.ConnectTimeout("DNS 解析超时") from None
    ips = [item[4][0] for item in addresses]
    if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
        raise UnsafeURL("URL 解析到非公开地址")
    host = parsed.netloc.decode('ascii')
    return parsed.copy_with(host=ips[0]), host


def extract_text_from_html(html: str) -> str:
    """从 HTML 中提取有界正文。"""
    text = trafilatura.extract(html)
    if not text:
        raise ValueError("无法从 HTML 中提取正文")
    return text.strip()[:MAX_TEXT_CHARS]


def fetch_html(url: str, timeout: float | None = None) -> str:
    """逐跳验证并固定连接地址，读取有界 HTML。"""
    budget = timeout if timeout is not None else settings.fetch_timeout
    deadline = time.monotonic() + budget
    with httpx.Client(trust_env=False, follow_redirects=False,
                      limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for _ in range(MAX_REDIRECTS + 1):
            # 先看预算再看地址：预算耗尽时 public_target 会拿到 0.01s 去解析 DNS，
            # 于是失败被报成「DNS 解析超时」，掩盖了「总时间用完」这个真实原因。
            left = deadline - time.monotonic()
            if left <= 0:
                raise httpx.ReadTimeout("网页抓取超过总时间预算")
            pinned, host = public_target(url, timeout=min(settings.fetch_dns_timeout, left))
            left = deadline - time.monotonic()
            if left <= 0:
                raise httpx.ReadTimeout("网页抓取超过总时间预算")
            limits = httpx.Timeout(left, connect=min(settings.fetch_connect_timeout, left))
            with client.stream("GET", pinned, timeout=limits,
                               headers={"Host": host, "User-Agent": "StarForge/1.0", "Accept-Encoding": "identity"},
                               extensions={"sni_hostname": httpx.URL(url).host}) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError("重定向缺少目标地址")
                    url = str(httpx.URL(url).join(location))
                    continue
                resp.raise_for_status()
                if int(resp.headers.get("content-length", "0")) > MAX_PAGE_BYTES:
                    raise ValueError("网页体积过大")
                body = bytearray()
                for chunk in resp.iter_bytes():
                    if time.monotonic() > deadline:
                        raise httpx.ReadTimeout("网页抓取超过总时间预算")
                    body.extend(chunk)
                    if len(body) > MAX_PAGE_BYTES:
                        raise ValueError("网页体积过大")
                return FetchedHTML(body.decode(resp.encoding or "utf-8", errors="replace"), url)
    raise ValueError("网页重定向次数过多")


def fetch_text(url: str, timeout: float | None = None) -> str:
    """使用同一安全下载边界抓取网页并提取有界正文。"""
    return extract_text_from_html(fetch_html(url, timeout))


_QUOTA_MARKERS = ("payment required", "insufficient credits", "out of credits")


def is_quota_error(exc: Exception | str) -> bool:
    """判断云抓取错误是否为额度不足。"""
    return any(m in str(exc).lower() for m in _QUOTA_MARKERS)


def fetch_via_cloud(url: str) -> str:
    """校验初始目标后交给云服务抓取，返回有界正文。"""
    from firecrawl import Firecrawl
    public_target(url)
    if not settings.firecrawl_api_key:
        raise RuntimeError("未配置 firecrawl_api_key，无法走服务端抓取")
    doc = Firecrawl(api_key=settings.firecrawl_api_key,
                    timeout=settings.fetch_cloud_timeout_ms / 1000 + 5, max_retries=0).scrape(
        url, formats=["markdown"], only_main_content=True,
        timeout=settings.fetch_cloud_timeout_ms,
    )
    text = (getattr(doc, "markdown", None) or "").strip()
    if not text:
        raise ValueError("服务端抓取返回空正文")
    return text[:MAX_TEXT_CHARS]
