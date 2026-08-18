from pydantic import BaseModel
from tavily import TavilyClient

from starforge.config import settings


class SearchResult(BaseModel):
    url: str
    title: str
    content: str


def search(query: str, max_results: int = 5) -> list[SearchResult]:
    client = TavilyClient(api_key=settings.tavily_api_key)
    resp = client.search(query=query, max_results=max_results, search_depth="basic")
    return [
        SearchResult(
            url=r["url"], title=r.get("title", ""), content=r.get("content", "")
        )
        for r in resp.get("results", [])  #get("results", []):再results里取值，取不到就用默认值[]
    ]
