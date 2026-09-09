import httpx
import trafilatura

from starforge.config import settings


def extract_text_from_html(html: str) -> str:
    text = trafilatura.extract(html)
    if not text:
        raise ValueError("无法从 HTML 中提取正文")
    return text.strip()


def fetch_text(url: str, timeout: float | None = None) -> str:
    """抓取网页正文。timeout 默认取 settings.fetch_timeout（可配，默认 10s）——收紧单 URL 等待，
    避免慢源/拒连源（403/timeout）拖垮整轮问答或测评。失败由上层 except 快速返回。
    """
    resp = httpx.get(
        url,
        timeout=timeout if timeout is not None else settings.fetch_timeout,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        },
        follow_redirects=True,
    )
    resp.raise_for_status()
    return extract_text_from_html(resp.text)
