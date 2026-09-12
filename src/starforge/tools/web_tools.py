"""联网工具（LangChain @tool 定义）：网页搜索 + 网页抓取。

底层 provider 在 search.py / fetch.py，这里是 agent 可调用的工具层。
"""

from langchain_core.tools import tool

from starforge.cache import semantic_get, semantic_set
from starforge.config import settings
from starforge.tools.contract import tool_failure
from starforge.tools.fetch import fetch_text
from starforge.tools.search import BochaProvider, FallbackProvider, FirecrawlProvider, TavilyProvider


@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。

    内部按顺序尝试 Firecrawl → Tavily → 博查，配额不足时自动切换。
    语义缓存：与历史搜索同义的问题（如"太阳的东升西落"/"太阳的起落"）直接复用结果，省 API 配额。"""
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
