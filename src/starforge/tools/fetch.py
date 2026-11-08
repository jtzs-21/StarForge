"""受地址、跳转、体积与时间预算约束的网页与 PDF 抓取。"""

import io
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
MAX_PDF_BYTES = 6_000_000
MAX_TEXT_CHARS = 24000
MAX_PDF_PAGES = 40
MAX_REDIRECTS = 5
_dns_pool = BoundedExecutor(2, name="fetch-dns")


class FetchedText(str):
    """保留重定向后的实际 URL，同时兼容现有字符串处理。"""

    source_url: str

    def __new__(cls, text: str, source_url: str):
        value = super().__new__(cls, text)
        value.source_url = source_url
        return value


FetchedHTML = FetchedText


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


def looks_like_pdf(content_type: str, body: bytes) -> bool:
    """按 content-type 与 `%PDF-` 魔数判断响应体是不是 PDF。"""
    return "pdf" in (content_type or "").lower() or body[:5] == b"%PDF-"


def extract_text_from_pdf(body: bytes) -> str:
    """从 PDF 字节里抽正文（页数与字数都有上限）。"""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(body), strict=False)
        pages = reader.pages[:MAX_PDF_PAGES]
        text = "\n\n".join((page.extract_text() or "").strip() for page in pages)
    except Exception as exc:
        raise ValueError(f"PDF 解析失败: {exc}") from exc
    text = text.strip()
    if not text:
        raise ValueError("PDF 里没有可提取的文字（可能是扫描件）")
    return text[:MAX_TEXT_CHARS]


def deadline_for(content_type: str, deadline: float) -> float:
    """PDF 给更长的下载预算，网页沿用原预算。"""
    if "pdf" not in (content_type or "").lower():
        return deadline
    # 一篇 2MB 的论文下载实测就要 10s 以上，沿用网页的 10s 会砍在下载中途、
    # 报出来还像是「PDF 坏了」。只延长、不缩短调用方给的预算。
    return max(deadline, time.monotonic() + settings.fetch_pdf_timeout)


def fetch_http(url: str, timeout: float | None = None) -> tuple[bytes, str, str, str]:
    """逐跳验证并固定连接地址，返回 (响应体, 编码, content-type, 最终 URL)。"""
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
                content_type = resp.headers.get("content-type", "")
                cap = MAX_PDF_BYTES if "pdf" in content_type.lower() else MAX_PAGE_BYTES
                deadline = deadline_for(content_type, deadline)
                if int(resp.headers.get("content-length", "0")) > cap:
                    raise ValueError("网页体积过大")
                body = bytearray()
                for chunk in resp.iter_bytes():
                    if time.monotonic() > deadline:
                        raise httpx.ReadTimeout("网页抓取超过总时间预算")
                    body.extend(chunk)
                    if len(body) > cap:
                        raise ValueError("网页体积过大")
                return bytes(body), resp.encoding or "utf-8", content_type, url
    raise ValueError("网页重定向次数过多")


def fetch_html(url: str, timeout: float | None = None) -> str:
    """读取有界 HTML 原文（不做正文抽取）。"""
    body, encoding, _content_type, final_url = fetch_http(url, timeout)
    return FetchedText(body.decode(encoding, errors="replace"), final_url)


def fetch_text(url: str, timeout: float | None = None) -> str:
    """抓取网页或 PDF 并提取有界正文。"""
    body, encoding, content_type, final_url = fetch_http(url, timeout)
    if looks_like_pdf(content_type, body):
        return FetchedText(extract_text_from_pdf(body), final_url)
    return FetchedText(extract_text_from_html(body.decode(encoding, errors="replace")),
                       final_url)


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
