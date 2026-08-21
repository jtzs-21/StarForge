import httpx
import trafilatura


def extract_text_from_html(html: str) -> str:
    text = trafilatura.extract(html)
    if not text:
        raise ValueError("无法从 HTML 中提取正文")
    return text.strip()


def fetch_text(url: str, timeout: float = 15.0) -> str:
    resp = httpx.get(
        url,
        timeout=timeout,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        },
        follow_redirects=True,
    )
    resp.raise_for_status()
    return extract_text_from_html(resp.text)
