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


class StubProvider(SearchProvider):
    """测试用：返回固定结果，不联网。"""

    def __init__(self, results: list[SearchResult]):
        self._results = results

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return self._results[:max_results]
