import json
from typing import TypedDict

import httpx
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver

from starforge.config import settings
from starforge.tools.search import TavilyProvider


class ResearchState(TypedDict):
    topic: str
    plan: list[str]
    search_results: list[str]
    notes: list[str]
    report: str
    retry_count: int  #搜索次数


def _build_llm() -> ChatDeepSeek:
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0.3,
        http_client=httpx.Client(trust_env=False),  # DeepSeek 国内可达，绕过系统代理
    )


def _extract_json(text: str) -> str:
    """去掉模型输出里可能的 ```json 代码块包裹。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


def plan_node(state: ResearchState) -> dict:
    """工位1：把主题拆成 3-4 个可搜索的子问题。"""
    llm = _build_llm()
    prompt = (
        "你是太空研究规划师。把研究主题拆分为 3-4 个具体、可搜索的子问题。\n"
        f"主题：{state['topic']}\n"
        '只输出 JSON：{"queries": ["子问题1", "子问题2", ...]}'
    )
    resp = llm.invoke(prompt)
    data = json.loads(_extract_json(resp.content))
    return {"plan": data["queries"]}


def search_node(state: ResearchState) -> dict:
    """工位2：对每个子问题搜索，收集原始资料。"""
    provider = TavilyProvider(settings.tavily_api_key)
    results = []
    for q in state["plan"]:
        for r in provider.search(q, max_results=3):
            results.append(f"- [{r.title}]({r.url})\n{r.content}")
    return {"search_results": results, "retry_count": state["retry_count"] + 1}


def route_after_search(state: ResearchState) -> str:
    """质检员：搜索没结果且还没重试过 → 回去重搜；否则继续总结。"""
    if not state["search_results"] and state["retry_count"] < 2:
        return "search"
    return "summarize"



def summarize_node(state: ResearchState) -> dict:
    """工位3：LLM 把每条资料提炼成要点。"""
    llm = _build_llm()
    notes = []
    for item in state["search_results"]:
        prompt = f"请用 100 字以内总结下面资料的核心信息。\n资料：{item[:3000]}"
        notes.append(llm.invoke(prompt).content.strip())
    return {"notes": notes}


def synthesize_node(state: ResearchState) -> dict:
    """工位4：LLM 把要点合成最终报告。"""
    llm = _build_llm()
    notes_txt = "\n\n".join(state["notes"])
    prompt = (
        "根据以下研究要点，用 Markdown 写一份详细、内容丰富的结构化研究报告"
        "（含总览和分节），引用来源链接。\n"
        f"主题：{state['topic']}\n"
        f"要点：\n{notes_txt}"
    )
    resp = llm.invoke(prompt)
    return {"report": resp.content.strip()}


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_node)
    graph.add_node("search", search_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "search")
    graph.add_conditional_edges(
        "search", 
        route_after_search, 
        {"search": "search", "summarize": "summarize"}
    )

    graph.add_edge("summarize", "synthesize")
    graph.add_edge("synthesize", END)
    memory = InMemorySaver()
    return graph.compile(checkpointer=memory)



if __name__ == "__main__":
    app = build_graph()
    config = {"configurable": {"thread_id": "research-1"}}  # 给这局起个档案编号
    result = app.invoke({"topic": "木星大红斑", "retry_count": 0}, config=config)
    print(f"\n===== 最终报告（前 300 字）=====\n{result['report'][:300]}")
    state = app.get_state(config)                            # 查档案
    print("\n===== 存档状态（记忆）=====")
    print("存档字段:", list(state.values.keys()))
    print("plan 有", len(state.values["plan"]), "个子问题")
    print("notes 有", len(state.values["notes"]), "条要点")

