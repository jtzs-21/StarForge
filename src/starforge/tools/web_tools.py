"""联网工具（LangChain @tool 定义）：网页搜索 + 网页抓取。"""

import logging
import threading
import time
import zlib
from urllib.parse import urlparse

import httpx
from langchain_core.tools import tool

from starforge.core.cache import page_get, page_set, page_set_many, semantic_get, semantic_set
from starforge.core.coordination import search_singleflight
from starforge.config import settings
from starforge.tools.contract import tool_failure, wrap_untrusted
from starforge.tools.fetch import DNSBusy, UnsafeURL, fetch_text, fetch_via_cloud, is_quota_error
from functools import lru_cache

logger = logging.getLogger(__name__)
from starforge.tools.search import DeepSeekSearchProvider, BochaProvider, FallbackProvider, FirecrawlProvider, TavilyProvider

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
    # 已有结果直接返回，避免为热缓存创建分布式租约和续租线程。
    cached = semantic_get(query)
    if cached is not None:
        return wrap_untrusted(cached, "search")
    with _query_lock(query), search_singleflight(query) as leader:
        cached = semantic_get(query)
        if cached is not None:
            return wrap_untrusted(cached, "search")
        if not leader:
            return tool_failure("搜索容量", RuntimeError("相同搜索仍在处理中"), "请稍后重试。")
        try:
            providers = []
            # DeepSeek 搜索一次就带回正文（实测 0.7s / 5 条），其余家只给标题摘要，
            # 还要本地再抓一遍，所以把它放在最前。
            for builder, key in ((DeepSeekSearchProvider, settings.deepseek_api_key),
                                 (FirecrawlProvider, settings.firecrawl_api_key),
                                 (TavilyProvider, settings.tavily_api_key),
                                 (BochaProvider, settings.bocha_api_key)):
                if key:
                    try:
                        providers.append(_provider(builder, key))
                    except Exception:
                        logger.warning("搜索提供商初始化失败：%s", builder.__name__)
            results = FallbackProvider(providers).search(query)
            # 标注「已含正文」：搜索服务（DeepSeek）直接带回正文，模型若不知情会
            # 再对每条结果调一次 fetch_web_page，白花 5~8 秒（实测 5 次抓取全白费）。
            text = "\n".join(
                f"- {r.title}: {r.url}\n（以下为正文节选，通常足够作答；"
                f"仅当确实缺少关键细节时才用 fetch_web_page）\n{r.content[:2500]}"
                for r in results
            )[:18000]
            semantic_set(query, text, ttl=3600)
            # 搜索已经带回正文，按 **URL** 再存一份：这样后续 fetch_web_page(同一网址)
            # 或别的专家再查这条链接时不必重新抓一遍（以前只有按查询词的整串缓存）。
            page_set_many((r.url, r.content, "search") for r in results
                          if r.content and len(r.content) >= _PAGE_CACHE_MIN)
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


_PAGE_CACHE_MIN = 200      # 太短的片段不值得进缓存（多半是导航栏/错误页）


@tool
def fetch_web_page(url: str) -> str:
    """抓取单个网页或 PDF 的正文。仅在用户直接给出网址时调用；搜索结果已自带正文，无需再抓。"""
    cached = page_get(url)
    if cached and cached.get("text"):
        # **搜索已带回的正文也直接用**（source="search"）：DeepSeek 搜索一次就带正文，
        # 这条链接的内容我们已经有了 —— 再真抓一遍是白花 5~8 秒。
        # 只有缓存里完全没有这条 URL 时才真抓（用户直接给网址的场景）。
        return wrap_untrusted(cached["text"], "page", url=url)
    host = _host_key(url)
    local_error: Exception | None = None
    if not _local_is_dead(host):
        try:
            page_text = fetch_text(url)
            page_set(url, page_text, "fetch")
            return wrap_untrusted(page_text, "page", url=url)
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
            page_text = fetch_via_cloud(url)
            page_set(url, page_text, "fetch")
            return wrap_untrusted(page_text, "page", url=url)
        except Exception as cloud_exc:
            if is_quota_error(cloud_exc):
                _mark_cloud_dead()
            else:
                logger.warning("[fetch] %s 本地与服务端都失败：本地=%s 服务端=%s",
                               url[:80], local_error or "（本地已跳过）", cloud_exc)
            cloud_error = cloud_exc
    else:
        cloud_error = None
    if cached and cached.get("text"):
        # 抓不到就退回搜索带回来的那一段 —— 那是真内容，比让模型"改用摘要"强
        logger.info("[fetch] %s 抓取失败，退回搜索节选（%d 字）", url[:80],
                    cached.get("chars") or 0)
        return wrap_untrusted(cached["text"], "page", url=url)
    reason = local_error or cloud_error or "本地与服务端均不可用"
    return tool_failure("抓取", reason, "可改用搜索摘要回答。")
