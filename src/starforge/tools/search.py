import httpx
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


class TavilyProvider(SearchProvider):
    def __init__(self, api_key: str):
        self._client = TavilyClient(api_key=api_key)
        # Tavily 国内直连可达，绕过系统代理（梯子），避免 TLS 连接被重置
        self._client.session.trust_env = False

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        resp = self._client.search(
            query=query, max_results=max_results, search_depth="basic"
        )
        return [
            SearchResult(
                url=r["url"], title=r.get("title", ""), content=r.get("content", "")
            )
            for r in resp.get("results", [])
        ]


#同时能做搜索 + 抓取
class FirecrawlProvider(SearchProvider):
    """用 Firecrawl 搜索（返回标题/URL/描述）。"""

    def __init__(self, api_key: str):
        self._client = Firecrawl(api_key=api_key)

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
            try:
                return p.search(query, max_results=max_results)
            except Exception as exc:
                errors.append(f"{type(p).__name__}: {exc}")
        raise RuntimeError("所有搜索 provider 均失败；" + "；".join(errors))


class StubProvider(SearchProvider):
    """测试用：返回固定结果，不联网。"""

    def __init__(self, results: list[SearchResult]):
        self._results = results

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return self._results[:max_results]
