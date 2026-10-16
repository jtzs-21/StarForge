"""联网工具（LangChain @tool 定义）：网页搜索 + 网页抓取。

底层 provider 在 search.py / fetch.py，这里是 agent 可调用的工具层。
"""

import logging
import threading
import time
from urllib.parse import urlparse

import httpx
from langchain_core.tools import tool

from starforge.core.cache import semantic_get, semantic_set
from starforge.config import settings
from starforge.tools.contract import tool_failure, wrap_untrusted
from starforge.tools.fetch import fetch_text, fetch_via_cloud, is_quota_error

logger = logging.getLogger(__name__)
from starforge.tools.search import BochaProvider, FallbackProvider, FirecrawlProvider, TavilyProvider

_query_locks: dict[str, threading.Lock] = {}
_query_locks_guard = threading.Lock()
_MAX_QUERY_LOCKS = 256


def _query_lock(query: str) -> threading.Lock:
    with _query_locks_guard:
        if len(_query_locks) >= _MAX_QUERY_LOCKS:
            for k in [k for k, v in _query_locks.items() if not v.locked()]:
                del _query_locks[k]
        return _query_locks.setdefault(query, threading.Lock())


@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。

    内部按顺序尝试 Firecrawl → Tavily → 博查，配额不足时自动切换。
    语义缓存：与历史搜索同义的问题（如"太阳的东升西落"/"太阳的起落"）直接复用结果，省 API 配额；
    并发去重：同一批里连发的相同 query 只真正搜一次（见 _query_lock）。

    返回值包在 `<untrusted_data>` 标签中：搜索结果是完全不可信的外部输入
    （页面可在标题/摘要里写指令），标签是提示词层声明的锚点（见 contract.wrap_untrusted）。
    缓存里存的仍是未包裹原文。"""
    with _query_lock(query):
        cached = semantic_get(query)
        if cached is not None:
            return wrap_untrusted(cached, "search")
        provider = FallbackProvider([
            FirecrawlProvider(settings.firecrawl_api_key),
            TavilyProvider(settings.tavily_api_key),
            BochaProvider(settings.bocha_api_key),
        ])
        try:
            results = provider.search(query)
            text = "\n".join(f"- {r.title}: {r.url}\n{r.content}" for r in results)
            semantic_set(query, text, ttl=3600)
            return wrap_untrusted(text, "search")
        except Exception as exc:
            return tool_failure("搜索", exc, "请基于已知知识回答，不要编造。")


_FAILED_TTL = 300.0
_MAX_FAILED = 256
_local_dead_hosts: dict[str, float] = {}
_failed_guard = threading.Lock()


def _host_key(url: str) -> str:
    return urlparse(url).netloc or url


def _local_is_dead(host: str) -> bool:
    """该主机的**本地**抓取是否刚失败过（是则直接走服务端，别白等）。"""
    now = time.monotonic()
    with _failed_guard:
        exp = _local_dead_hosts.get(host)
        if exp is None:
            return False
        if exp < now:
            del _local_dead_hosts[host]
            return False
        return True


def _mark_local_dead(host: str) -> None:
    with _failed_guard:
        if len(_local_dead_hosts) >= _MAX_FAILED:
            now = time.monotonic()
            for k in [k for k, v in _local_dead_hosts.items() if v < now]:
                del _local_dead_hosts[k]
        _local_dead_hosts[host] = time.monotonic() + _FAILED_TTL


_CLOUD_DEAD_TTL = 1800.0
_cloud_dead_until = 0.0


def _cloud_is_dead() -> bool:
    return time.monotonic() < _cloud_dead_until


def _mark_cloud_dead() -> None:
    """服务端抓取额度用尽 → 冷却一段时间。"""
    global _cloud_dead_until
    _cloud_dead_until = time.monotonic() + _CLOUD_DEAD_TTL
    logger.warning("[fetch] 服务端抓取额度用尽，暂停 %.0f 分钟（本地抓取不受影响）",
                   _CLOUD_DEAD_TTL / 60)


@tool
def fetch_web_page(url: str) -> str:
    """打开给定网页 URL，提取正文全文。搜索摘要不够用时，用它获取原文细节。

    **两层**：先本地抓（快、免费，实测 36/42 命中、中位 3.5s），失败再走 Firecrawl
    的**服务端**抓取 —— 服务端是另一条网络路径，本地连不上的站点它往往能抓到。
    这也是主流 agent 项目的标准形态（先 Readability、失败回退到配好的 provider）。

    服务端**没额度时整条跳过**（见 `_cloud_is_dead`），此时只有本地那一层。

    成功返回值包在 `<untrusted_data>` 标签中：整页正文是完全不可信的外部输入
    （HTML 注释/CSS 隐藏文本里的指令会原样进来），标签是提示词层声明的锚点。
    """
    host = _host_key(url)
    local_error: Exception | None = None
    if not _local_is_dead(host):
        try:
            return wrap_untrusted(fetch_text(url), "page", url=url)
        except Exception as exc:
            local_error = exc
            if isinstance(exc, httpx.TransportError):
                _mark_local_dead(host)
    if not _cloud_is_dead():
        try:
            return wrap_untrusted(fetch_via_cloud(url), "page", url=url)
        except Exception as cloud_exc:
            if is_quota_error(cloud_exc):
                _mark_cloud_dead()
            else:
                logger.warning("[fetch] %s 本地与服务端都失败：本地=%s 服务端=%s",
                               url[:80], local_error or "（本地已跳过）", cloud_exc)
            cloud_error = cloud_exc
    else:
        cloud_error = None
    reason = local_error or cloud_error or "本地与服务端均不可用"
    return tool_failure("抓取", reason, "可改用搜索摘要回答。")
