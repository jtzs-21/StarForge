import json
from typing import TypedDict

import httpx
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import END, START, StateGraph
import operator
from typing import Annotated
from langgraph.checkpoint.memory import InMemorySaver


from starforge.config import settings
from starforge.tools.search import TavilyProvider
from starforge.memory import save_research, search_research
from starforge.astronomy import plan_observation
from starforge.nasa import apod, neo_browse


class AgentState(TypedDict):
    request: str
    next: str
    answer: str
    review_pass: bool        # 评审是否通过
    review_comment: str      # 评审意见
    retry_count: int         # 返修次数
    conversation: Annotated[list[str], operator.add]   # 追加式对话历史


def _build_llm() -> ChatDeepSeek:
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0.3,
        http_client=httpx.Client(trust_env=False),
    )


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


# ========== 研究员专家：完整的 Agent（有搜索工具）==========

@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。"""
    provider = TavilyProvider(settings.tavily_api_key)
    results = provider.search(query)
    return "\n".join(f"- {r.title}: {r.url}\n{r.content}" for r in results)


def build_researcher():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[search_web],
        system_prompt="你是 StarForge 太空研究员专家。用户会提出太空/天文问题，"
        "请用搜索工具收集真实资料后，给出有依据、内容丰富的回答，并附来源。"
        "判断当前搜索到的资料够不够全面，若不够全面可以再次搜索，直到你认为可以完整回答用户问题为止",
    )


researcher_agent = build_researcher()   # 模块级构建一次，Agent 对象可复用


def researcher_node(state: AgentState) -> dict:
    """研究员专家：先查长期记忆（命中引用），再研究，研究完存结论。"""
    history = "\n".join(state.get("conversation", []))

    # ① 查长期记忆：以前研究过相关主题吗？
    memories = search_research(state["request"])
    memory_text = "\n".join(
        f"- {m['entity'].get('text', '')}" for m in memories
    ) if memories else "（无相关记忆）"

    # ② 研究：把记忆作为背景 + 时效性提醒 一起给模型
    result = researcher_agent.invoke(
        {"messages": [
            {"role": "system", "content": (
                "以下是长期记忆中的研究结论（历史背景）：\n"
                f"{memory_text}\n"
                "注意：如果用户问的是最新动态（含'最新/2026/最近'等时效词），"
                "必须用搜索工具获取最新信息，不能只依赖记忆。\n"
                "另外参考之前的研究对话：\n" + history
            )},
            {"role": "user", "content": state["request"]},
        ]}
    )
    answer = ""
    for msg in reversed(result["messages"]):
        if msg.type == "ai" and msg.content:
            answer = msg.content
            break

    # ③ 存结论到长期记忆
    save_research(state["request"][:50], answer[:200])

    return {"answer": answer, "conversation": [f"助手：{answer[:200]}"]}


# ========== 观星专家：调 plan_observation 工具 ==========

@tool
def observe_sky(target: str, location: str = "北京") -> str:
    """生成观星观测计划：给定天体名（如木星/天狼星）和地点（如上海），返回最佳观测时间和方位。"""
    return plan_observation(target, location)


def build_observer():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[observe_sky],
        system_prompt="你是 StarForge 观星规划专家。用户会问观测问题（如'今晚看木星'），"
        "请判断目标天体（木星/火星/天狼星等）和地点，调用观测工具生成观测计划。",
    )


observer_agent = build_observer()


def observer_node(state: AgentState) -> dict:
    """观星专家：调观星 Agent（它会自己提取天体/地点并调工具）。"""
    result = observer_agent.invoke(
        {"messages": [{"role": "user", "content": state["request"]}]}
    )
    answer = ""
    for msg in reversed(result["messages"]):
        if msg.type == "ai" and msg.content:
            answer = msg.content
            break
    return {"answer": answer, "conversation": [f"助手：{answer[:200]}"]}


# ========== 数据研究员专家：调 NASA 数据 + 搜索 ==========

@tool
def nasa_apod(date: str = "") -> str:
    """获取 NASA 每日天文图片（APOD）的标题、说明和链接。"""
    return apod(date)


@tool
def nasa_neo(limit: int = 5) -> str:
    """获取近地天体（小行星）的结构化数据：名称、直径、是否危险。"""
    return neo_browse(limit)


def build_data_researcher():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[nasa_apod, nasa_neo, search_web],   # NASA 数据 + 搜索背景
        system_prompt="你是 StarForge 航天数据研究员。用户想要权威航天数据（如每日天文图、"
        "小行星、近地天体）时，用 NASA 工具获取结构化数据，必要时用搜索补充背景。",
    )


data_researcher_agent = build_data_researcher()


def data_researcher_node(state: AgentState) -> dict:
    """数据研究员专家：调数据研究员 Agent（自主决定用 NASA 工具还是搜索）。"""
    result = data_researcher_agent.invoke(
        {"messages": [{"role": "user", "content": state["request"]}]}
    )
    answer = ""
    for msg in reversed(result["messages"]):
        if msg.type == "ai" and msg.content:
            answer = msg.content
            break
    return {"answer": answer, "conversation": [f"助手：{answer[:200]}"]}



# ========== 闲聊专家：无工具 ==========

def chatbot_node(state: AgentState) -> dict:
    llm = _build_llm()
    resp = llm.invoke(f"你是友好的太空闲聊助手。请轻松地回答：{state['request']}")
    return {"answer": resp.content.strip(), "conversation": [f"助手：{resp.content.strip()[:200]}"]}



def reviewer_node(state: AgentState) -> dict:
    """评审专家：检查研究回答质量。"""
    llm = _build_llm()
    prompt = (
        "你是评审专家。检查研究回答：内容是否充分、是否有依据和来源。\n"
        f"回答：{state['answer'][:2000]}\n"
        '只输出 JSON：{"pass": true 或 false, "comment": "简短评审意见"}'
    )
    resp = llm.invoke(prompt)
    data = json.loads(_extract_json(resp.content))
    return {
        "review_pass": data["pass"],
        "review_comment": data["comment"],
        "retry_count": state["retry_count"] + 1,
    }


def route_after_review(state: AgentState) -> str:
    """评审裁判：不通过且没超 3 次 → 回研究员返修；否则结束。"""
    if not state["review_pass"] and state["retry_count"] < 3:
        return "researcher"
    return END



# ========== 总指挥 ==========

def supervisor_node(state: AgentState) -> dict:
    llm = _build_llm()
    prompt = (
        "你是总指挥。判断用户请求的类型：\n"
        "- 想了解太空/天文知识、要一份研究 → research\n"
        "- 问观测（'今晚看什么/几点看'）→ observe\n"
        "- 要航天数据（'NASA/小行星/每日天文图/近地天体'）→ data\n"
        "- 日常闲聊 → chat\n"
        f"用户请求：{state['request']}\n"
        '只输出 JSON：{"next": "research"} 或 {"next": "observe"} 或 {"next": "data"} 或 {"next": "chat"}'
    )


    resp = llm.invoke(prompt)
    data = json.loads(_extract_json(resp.content))
    return {"next": data["next"], "conversation": [f"用户：{state['request']}"]}



def route_after_supervisor(state: AgentState) -> str:
    if state["next"] == "research":
        return "researcher"
    if state["next"] == "observe":
        return "observer"
    if state["next"] == "data":
        return "data_researcher"
    return "chatbot"




def build_multiagent():
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("chatbot", chatbot_node)
    graph.add_node("observer", observer_node)
    graph.add_node("data_researcher", data_researcher_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"researcher": "researcher", "observer": "observer",
         "data_researcher": "data_researcher", "chatbot": "chatbot"},
    )
    graph.add_edge("researcher", "reviewer")
    graph.add_conditional_edges(
        "reviewer", 
        route_after_review, 
        {"researcher": "researcher", END: END}
    )
    graph.add_edge("observer", END)
    graph.add_edge("data_researcher", END)
    graph.add_edge("chatbot", END)
    return graph.compile(checkpointer=InMemorySaver())



if __name__ == "__main__":
    app = build_multiagent()
    config = {"configurable": {"thread_id": "multi-1"}}   # 同一线程 = 同一段对话
    q1 = "木星大红斑是什么"
    print(f"第一问：{q1}")
    r1 = app.invoke({"request": q1, "retry_count": 0}, config=config)
    print(f"路由：{r1['next']} | 回答前80字：{r1['answer'][:80]}")
    q2 = "刚才说的那个风暴，它有多深？"
    print(f"\n第二问：{q2}（考验记忆）")
    r2 = app.invoke({"request": q2, "retry_count": 0}, config=config)
    print(f"路由：{r2['next']} | 回答前150字：{r2['answer'][:150]}")


