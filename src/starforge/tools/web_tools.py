"""联网工具（LangChain @tool 定义）：网页搜索 + 网页抓取。

底层 provider 在 search.py / fetch.py，这里是 agent 可调用的工具层。
"""

import threading

from langchain_core.tools import tool

from starforge.core.cache import semantic_get, semantic_set
from starforge.config import settings
from starforge.tools.contract import tool_failure
from starforge.tools.fetch import fetch_text
from starforge.tools.search import BochaProvider, FallbackProvider, FirecrawlProvider, TavilyProvider

# 同 query 的并发去重锁。**为什么需要**：LangGraph 的 ToolNode 会把同一条
# AIMessage 里的多个工具调用**并行**执行，而模型实测会在一批里连发好几个相同的
# query（探针记录：同一条 query 出现 4 次，每次都是不同的 call_id）。
# 它们同时走到 semantic_get，此时第一个还没把结果写回缓存，于是**全部 miss、
# 全部打真实网络** —— 语义缓存对这种并发重复完全无效。
# 按 query 加锁把相同 query 串行化：后到的在拿到锁之后必然命中缓存。
# 这把锁只影响**完全相同的** query，不同 query 之间不受影响（仍并行）。
_query_locks: dict[str, threading.Lock] = {}
_query_locks_guard = threading.Lock()
_MAX_QUERY_LOCKS = 256


def _query_lock(query: str) -> threading.Lock:
    with _query_locks_guard:
        if len(_query_locks) >= _MAX_QUERY_LOCKS:
            # 只清不在使用中的锁（被持有的锁清掉会让两个线程各拿一把，去重失效）
            for k in [k for k, v in _query_locks.items() if not v.locked()]:
                del _query_locks[k]
        return _query_locks.setdefault(query, threading.Lock())


@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。

    内部按顺序尝试 Firecrawl → Tavily → 博查，配额不足时自动切换。
    语义缓存：与历史搜索同义的问题（如"太阳的东升西落"/"太阳的起落"）直接复用结果，省 API 配额；
    并发去重：同一批里连发的相同 query 只真正搜一次（见 _query_lock）。"""
    with _query_lock(query):
        cached = semantic_get(query)
        if cached is not None:
            return cached
        provider = FallbackProvider([
            FirecrawlProvider(settings.firecrawl_api_key),
            TavilyProvider(settings.tavily_api_key),
            BochaProvider(settings.bocha_api_key),
        ])
        try:
            results = provider.search(query)
            text = "\n".join(f"- {r.title}: {r.url}\n{r.content}" for r in results)
            semantic_set(query, text, ttl=3600)
            return text
        except Exception as exc:
            return tool_failure("搜索", exc, "请基于已知知识回答，不要编造。")


@tool
def fetch_web_page(url: str) -> str:
    """打开给定网页 URL，提取正文全文。搜索摘要不够用时，用它获取原文细节。"""
    try:
        return fetch_text(url)
    except Exception as exc:
        return tool_failure("抓取", exc, "可改用搜索摘要回答。")
