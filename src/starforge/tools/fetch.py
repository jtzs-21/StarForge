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
    """抓取网页正文。timeout 默认取 settings.fetch_timeout（可配，默认 10s）——收紧单 URL 等待，
    避免慢源/拒连源（403/timeout）拖垮整轮问答或测评。失败由上层 except 快速返回。

    **连接阶段单独限时**（`settings.fetch_connect_timeout`，默认 3s）：实测慢的失败
    全在连接阶段（SSL 握手超时各 ~11s，即被读取上限卡满），而成功抓取的中位仅 3.6s。
    分开设之后，连不上的地址 3 秒就放弃，而慢但能读到的页面仍保留完整的读取预算 ——
    一刀切降整体超时会把后者一起打死。
    """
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


# 服务端抓取"额度用尽"的判据。Firecrawl 没额度时返回 HTTP 402，但 SDK 把它包装成
# 什么异常类型随版本变（实测消息就是下面第一、二条）。所以匹配消息文本而不是认类型 ——
# 换个 SDK 版本它照样认得出。**只认额度，不认限流**：限流是暂时的，熔断掉反而误伤。
_QUOTA_MARKERS = ("payment required", "insufficient credits", "out of credits")


def is_quota_error(exc: Exception | str) -> bool:
    """这个服务端抓取失败是"没额度"（而不是"这个 URL 抓不到"）吗。

    区分这两者是因为处置完全不同：URL 抓不到就该把真实原因告诉模型，让它决定换 URL
    还是放弃；没额度则是**整条服务端路径暂时不可用**，对每一个 URL 都会同样失败，
    该做的是把它整个跳过一段时间（见 `web_tools._mark_cloud_dead`）。
    """
    return any(m in str(exc).lower() for m in _QUOTA_MARKERS)


def fetch_via_cloud(url: str) -> str:
    """用 Firecrawl 的**服务端**抓取拿正文（本地抓不动时的兜底）。

    为什么需要这一层：本地 `httpx` 的请求是**从这台机器出去**的，某些站点在这个网络
    环境下根本连不上 —— 实测 `*.wikipedia.org` 被抓 6 次、**成功 0 次**、耗时 67 秒
    （占全部抓取时间的 28%），清一色 SSL 握手超时。那不是"这个站点抓不了"，而是
    "从我们这里抓不了"：服务端抓取走的是**另一条网络路径**。

    这也是主流 agent 项目的标准形态（OpenClaw 的 web_fetch：Readability 失败就回退到
    配好的 provider，捆绑的正是 Firecrawl）。我们本来就在给 Firecrawl 付搜索的钱
    （见 `search.py` 的 FallbackProvider），只是之前没把它当抓取用。

    失败抛异常，由上层决定是否记入失败备忘。
    """
    from firecrawl import Firecrawl          # 延迟导入：只有真需要兜底时才加载 SDK

    if not settings.firecrawl_api_key:
        raise RuntimeError("未配置 firecrawl_api_key，无法走服务端抓取")
    doc = Firecrawl(api_key=settings.firecrawl_api_key).scrape(
        url,
        formats=["markdown"],
        only_main_content=True,   # 与本地 trafilatura 对齐：只要正文，不要导航/页脚
        timeout=settings.fetch_cloud_timeout_ms,
    )
    text = (getattr(doc, "markdown", None) or "").strip()
    if not text:
        raise ValueError("服务端抓取返回空正文")
    return text
