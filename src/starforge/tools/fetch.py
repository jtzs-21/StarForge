import logging

import httpx
import trafilatura

from starforge.config import settings

logger = logging.getLogger(__name__)


def extract_text_from_html(html: str) -> str:
    text = trafilatura.extract(html)
    if not text:
        raise ValueError("无法从 HTML 中提取正文")
    return text.strip()


def fetch_text(url: str, timeout: float | None = None) -> str:
    """抓取网页正文；timeout 默认 settings.fetch_timeout，连接阶段另受 fetch_connect_timeout 限时。"""
    read = timeout if timeout is not None else settings.fetch_timeout
    connect = min(settings.fetch_connect_timeout, read)
    resp = httpx.get(
        url,
        timeout=httpx.Timeout(connect=connect, read=read, write=read, pool=connect),
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        },
        follow_redirects=True,
    )
    resp.raise_for_status()
    return extract_text_from_html(resp.text)


_QUOTA_MARKERS = ("payment required", "insufficient credits", "out of credits")


def is_quota_error(exc: Exception | str) -> bool:
    """这个服务端抓取失败是"没额度"（而不是"这个 URL 抓不到"）吗。"""
    return any(m in str(exc).lower() for m in _QUOTA_MARKERS)


def fetch_via_cloud(url: str) -> str:
    """用 Firecrawl 的**服务端**抓取拿正文（本地抓不动时的兜底）。"""
    from firecrawl import Firecrawl

    if not settings.firecrawl_api_key:
        raise RuntimeError("未配置 firecrawl_api_key，无法走服务端抓取")
    doc = Firecrawl(api_key=settings.firecrawl_api_key).scrape(
        url,
        formats=["markdown"],
        only_main_content=True,
        timeout=settings.fetch_cloud_timeout_ms,
    )
    text = (getattr(doc, "markdown", None) or "").strip()
    if not text:
        raise ValueError("服务端抓取返回空正文")
    return text
