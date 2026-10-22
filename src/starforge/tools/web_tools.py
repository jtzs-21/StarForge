"""联网工具（LangChain @tool 定义）：网页搜索 + 网页抓取。"""

import logging
import threading
import time
import zlib
from urllib.parse import urlparse

import httpx
from langchain_core.tools import tool

from starforge.core.cache import semantic_get, semantic_set
from starforge.config import settings
from starforge.tools.contract import tool_failure, wrap_untrusted
from starforge.tools.fetch import DNSBusy, UnsafeURL, fetch_text, fetch_via_cloud, is_quota_error
from functools import lru_cache

logger = logging.getLogger(__name__)
from starforge.tools.search import BochaProvider, FallbackProvider, FirecrawlProvider, TavilyProvider

_query_locks: dict[int, threading.Lock] = {}
_query_locks_guard = threading.Lock()
_MAX_QUERY_LOCKS = 256


def _query_lock(query: str) -> threading.Lock:
    """使用固定数量的分段锁，不驱逐正在被等待的查询锁。"""
    index = zlib.crc32(query.encode("utf-8")) % _MAX_QUERY_LOCKS
    with _query_locks_guard:
        return _query_locks.setdefault(index, threading.Lock())


@lru_cache(maxsize=8)
def _provider(builder, key: str):
    """复用配置相同的搜索提供商。"""
    return builder(key)


@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。"""
    with _query_lock(query):
        cached = semantic_get(query)
        if cached is not None:
            return wrap_untrusted(cached, "search")
        try:
            providers = []
            for builder, key in ((FirecrawlProvider, settings.firecrawl_api_key),
                                 (TavilyProvider, settings.tavily_api_key),
                                 (BochaProvider, settings.bocha_api_key)):
                if key:
                    try:
                        providers.append(_provider(builder, key))
                    except Exception:
                        logger.warning("搜索提供商初始化失败：%s", builder.__name__)
            results = FallbackProvider(providers).search(query)
            text = "\n".join(f"- {r.title}: {r.url}\n{r.content[:2500]}" for r in results)[:18000]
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
            if len(_local_dead_hosts) >= _MAX_FAILED:
                del _local_dead_hosts[min(_local_dead_hosts, key=_local_dead_hosts.get)]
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
    """打开给定网页 URL，提取正文全文。搜索摘要不够用时，用它获取原文细节。"""
    host = _host_key(url)
    local_error: Exception | None = None
    if not _local_is_dead(host):
        try:
            return wrap_untrusted(fetch_text(url), "page", url=url)
        except DNSBusy as exc:
            return tool_failure("抓取容量", exc, "可改用已有搜索摘要。")
        except UnsafeURL as exc:
            return tool_failure("抓取安全检查", exc)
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
