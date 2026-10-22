import re

import httpx
import time
from pydantic import BaseModel
from firecrawl import Firecrawl
from tavily import TavilyClient

from starforge.config import settings


class SearchResult(BaseModel):
    url: str
    title: str
    content: str


class SearchProvider:
    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        raise NotImplementedError


_LANG_SCOPE = re.compile(r"lang:[\w,]+")


class DeepSeekSearchProvider(SearchProvider):
    """DeepSeek 自研搜索：一次请求同时返回标题、摘要与正文。

    实测 5 条带正文约 0.7 秒，而「先搜标题、再本地抓正文」要 6 秒左右，
    所以它排在 provider 列表最前。计费按请求次数（1000 次 5 元），与条数无关。
    """

    URL = "https://api.deepseek.com/v1/tools/search"

    def __init__(self, api_key: str):
        self._key = api_key

    @staticmethod
    def _scoped(query: str) -> str:
        """给查询补语言范围：不加的话中文提问会返回法语/西班牙语页面。"""
        text = (query or "").strip()[:110]
        if "lang:" in text:
            return text
        return f"{text} lang:zh,en" if re.search(r"[\u4e00-\u9fff]", text) else f"{text} lang:en"

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        with httpx.Client(trust_env=False, timeout=20.0) as client:
            resp = client.post(
                self.URL,
                headers={"Authorization": f"Bearer {self._key}"},
                json={"query": self._scoped(query), "count": max(1, min(max_results, 50)),
                      "need_content": True},
            )
            resp.raise_for_status()
            data = resp.json()
        out: list[SearchResult] = []
        items = data.get("results") or []
        for item in items:
            url = str(item.get("url") or "")
            if not url:
                continue
            # 正文优先；没有正文时退回长摘要（600~800 字符，仍够模型阅读）
            content = str(item.get("content") or item.get("summary") or item.get("snippet") or "")
            out.append(SearchResult(url=url, title=str(item.get("title") or ""), content=content))
        return out


class TavilyProvider(SearchProvider):
    def __init__(self, api_key: str):
        self._client = TavilyClient(api_key=api_key)
        self._client.session.trust_env = False

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        resp = self._client.search(
            query=query, max_results=max_results, search_depth="basic", timeout=15
        )
        return [
            SearchResult(
                url=r["url"], title=r.get("title", ""), content=r.get("content", "")
            )
            for r in resp.get("results", [])
        ]


class FirecrawlProvider(SearchProvider):
    """用 Firecrawl 搜索（返回标题/URL/描述）。"""

    def __init__(self, api_key: str):
        self._client = Firecrawl(api_key=api_key, timeout=20, max_retries=0)

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        resp = self._client.search(query, limit=max_results)
        return [
            SearchResult(
                url=r.url,
                title=getattr(r, "title", "") or "",
                content=getattr(r, "description", "") or "",
            )
            for r in (resp.web or [])
        ]


class BochaProvider(SearchProvider):
    """用博查 AI 搜索（国内直连，返回标题/URL/摘要）。"""

    _URL = "https://api.bochaai.com/v1/web-search"

    def __init__(self, api_key: str):
        self._api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        resp = httpx.post(
            self._URL,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={"query": query, "summary": True, "count": max_results, "freshness": "noLimit"},
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("data", {}).get("webPages", {}).get("value", [])
        return [
            SearchResult(
                url=p.get("url", ""),
                title=p.get("name", ""),
                content=p.get("summary", p.get("snippet", "")),
            )
            for p in pages
        ]


class FallbackProvider(SearchProvider):
    """按顺序尝试多个 provider，第一个成功就返回（配额不足时自动切换）。"""

    def __init__(self, providers: list[SearchProvider]):
        self._providers = providers

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        errors = []
        for p in self._providers:
            if getattr(p, "_retry_at", 0.0) > time.monotonic():
                errors.append(f"{type(p).__name__}: 暂时不可用")
                continue
            try:
                result = p.search(query, max_results=max_results)
                if result:
                    return result
                errors.append(f"{type(p).__name__}: 无结果")
            except Exception as exc:
                p._retry_at = time.monotonic() + 30.0
                errors.append(f"{type(p).__name__}: {exc}")
        raise RuntimeError("所有搜索 provider 均失败；" + "；".join(errors))
