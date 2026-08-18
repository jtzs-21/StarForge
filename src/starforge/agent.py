from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
import httpx


from starforge.config import settings
from starforge.tools.fetch import fetch_text
from starforge.tools.search import TavilyProvider


@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。"""
    provider = TavilyProvider(settings.tavily_api_key)
    results = provider.search(query)
    return "\n".join(f"- {r.title}: {r.url}\n{r.content}" for r in results)


@tool
def read_webpage(url: str) -> str:
    """下载并提取网页正文内容。"""
    try:
        return fetch_text(url)
    except Exception as exc:
        return f"抓取失败（{exc}）。这个来源可能无法访问，请换一个来源或基于已有资料继续。"


def build_research_agent():
    model = ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0.3,
        http_client=httpx.Client(trust_env=False),  # DeepSeek 国内可达，绕过系统代理
    )
    return create_agent(
        model=model,
        tools=[search_web, read_webpage],
        system_prompt="你是 StarForge 太空研究专家。用户会给出一个太空/天文主题，"
        "请用搜索和阅读工具收集资料，最后你必须输出一段纯 JSON（不要用 Markdown "
        "代码块包裹），结构如下：\n"
        '{"topic": "主题", "summary": "150字总览", '
        '"sections": [{"heading": "章节标题", "content": "正文", '
        '"sources": ["来源url"]}], "sources": ["所有来源url"]}',

    )
