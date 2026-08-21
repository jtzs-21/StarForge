import json
import operator
from typing import Annotated, TypedDict

import httpx
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from starforge.config import settings
from starforge.astronomy import plan_observation
from starforge.memory import save_research, search_research
from starforge.nasa import apod, neo_browse
from starforge.tools.search import TavilyProvider


class AgentState(TypedDict):
    request: str
    next: str
    answer: str
    review_pass: bool
    review_comment: str
    retry_count: int
    memory_hits: int
    conversation: Annotated[list[str], operator.add]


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


def _history_text(state: AgentState) -> str:
    history = "\n".join(state.get("conversation", []))
    return f"\n\n以下是之前的对话历史，请结合上下文理解用户意图：\n{history}" if history else ""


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
        system_prompt=(
            "你是 StarForge 太空研究员专家。用户会提出太空/天文问题，"
            "请给文章起一个有深度的名字"
            "请用搜索工具收集真实资料，输出一份**格式完整、结构规范、内容丰富、报告详细**的 Markdown 调研报告。\n\n"
            "## 报告格式（严格遵循）：\n"
            "# {研究主题}\n"
            "> {一句话核心结论}\n\n"
            "## 📋 执行摘要\n"
            "- 用 3-5 个要点概括全文，每个要点后标注来源\n\n"
            "## 🧭 背景\n"
            "- 为什么研究这个主题、相关背景信息\n\n"
            "## 🔍 主要发现\n"
            "### {发现一}\n"
            "- 先给结论，再展开分析（带数据，标注来源）\n"
            "### {发现二}\n"
            "- ...\n\n"
            "## 🎯 结论与建议\n"
            "- 研究结论 + 下一步建议\n\n"
            "## 📚 来源\n"
            "- 每个来源一行：{标题} - {URL}\n\n"
            "## 写作规则：\n"
            "1. 每个事实主张都必须标注来源\n"
            "2. H1 只用于主题标题，分节用 H2，子节用 H3\n"
            "3. 每段一个核心观点，不超过 4 句\n"
            "4. 3 项以上数据对比时用 Markdown 表格\n"
            "5. 内容基于搜索到的真实资料，绝不编造\n"
            "6. 先判断资料是否够全面，不够就继续搜索，直到能完整回答\n"
            "7. 调用搜索工具时静默执行，不要输出'我来搜索/让我搜索'等过程性文字，只在最后一次性输出完整报告"
        ),
    )


researcher_agent = build_researcher()


def researcher_node(state: AgentState) -> dict:
    """研究员专家：先查长期记忆（命中引用），再研究，研究完存结论。"""
    history = "\n".join(state.get("conversation", []))

    memories = search_research(state["request"])
    memory_text = "\n".join(
        f"- {m['entity'].get('text', '')}" for m in memories
    ) if memories else "（无相关记忆）"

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

    if memories:
        answer = answer + f"\n\n> 📚 来源：本回答参考了 {len(memories)} 条历史研究记忆"

    return {"answer": answer, "memory_hits": len(memories), "conversation": [f"助手：{answer[:200]}"]}


# ========== 观星专家：调 plan_observation 工具 ==========

@tool
def observe_sky(target: str, location: str = "北京") -> str:
    """生成观星观测计划：给定天体名（如木星/天狼星）和地点（如上海），返回最佳观测时间和方位。"""
    try:
        return plan_observation(target, location)
    except Exception as exc:
        return f"观测规划失败：{exc}。请确认天体名和地点是否正确。"


def build_observer():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[observe_sky],
        system_prompt=(
            "你是 StarForge 观星规划专家。用户会问观测问题（如'今晚看木星'），"
            "请判断目标天体（木星/火星/天狼星等）和地点，调用观测工具生成观测计划。\n"
            "然后把它组织成**专业与通俗兼顾**的观测指南，分两部分输出：\n"
            "## 🔭 专业观测参数\n"
            "- 保留精确数据：天体名称（含英文）、高度角、方位角，用清晰列表/表格列出\n"
            "## 🌟 通俗解读\n"
            "- 把专业参数翻译成人话：方位角→'面朝哪个方向'、高度角→'在天上多高'\n"
            "- 补充实用提示：什么时候看、怎么找、注意什么\n"
            "- 语气亲切，像朋友教你观星"
        ),
    )


observer_agent = build_observer()


def observer_node(state: AgentState) -> dict:
    result = observer_agent.invoke(
        {"messages": [
            {"role": "system", "content": f"请结合对话历史理解用户意图。{_history_text(state)}"},
            {"role": "user", "content": state["request"]},
        ]}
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
        tools=[nasa_apod, nasa_neo, search_web],
        system_prompt="你是 StarForge 航天数据研究员。用户想要权威航天数据（如每日天文图、"
        "小行星、近地天体）时，用 NASA 工具获取结构化数据，必要时用搜索补充背景。",
    )


data_researcher_agent = build_data_researcher()


def data_researcher_node(state: AgentState) -> dict:
    result = data_researcher_agent.invoke(
        {"messages": [
            {"role": "system", "content": f"请结合对话历史理解用户意图。{_history_text(state)}"},
            {"role": "user", "content": state["request"]},
        ]}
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
    resp = llm.invoke(
        f"你是友好的太空闲聊助手。请轻松地回答：{state['request']}"
        f"{_history_text(state)}"
    )
    return {"answer": resp.content.strip(), "conversation": [f"助手：{resp.content.strip()[:200]}"]}


# ========== 评审专家 ==========

def reviewer_node(state: AgentState) -> dict:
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
    if not state["review_pass"] and state["retry_count"] < 3:
        return "researcher"
    return "memory_postprocess"


# ========== 记忆后处理 ==========

def memory_postprocess_node(state: AgentState) -> dict:
    """记忆后处理：LLM 判断是否存入长期记忆，压缩后存储。"""
    llm = _build_llm()
    prompt = (
        "你是记忆管理员。判断以下对话是否值得存入长期记忆。\n"
        f"用户请求：{state['request']}\n"
        f"助手回答：{state['answer'][:5000]}\n\n"
        "判断标准（符合任一即可存）：\n"
        "1. 研究结论：将报告压缩成全面摘要（150-200字），包含主要发现、数据和结论\n"
        "2. 用户偏好：提取用户提到的个人偏好（位置/兴趣/习惯）\n"
        "3. 关键词触发：用户明确说'记住/以后/别'等关键词\n"
        "4. 有价值的信息：回答中有值得长期保留的知识点\n\n"
        "如果值得存：输出 JSON {\"save\": true, \"content\": \"压缩后的记忆内容\"}\n"
        "如果不值得存：输出 JSON {\"save\": false, \"content\": \"\"}\n"
        "只输出 JSON，不要其他内容"
    )
    resp = llm.invoke(prompt)
    data = json.loads(_extract_json(resp.content))

    if data.get("save") and data.get("content"):
        save_research(state["request"][:30], data["content"])

    return {}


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
        "结合对话历史理解请求（用户可能引用之前的内容）。"
        f"{_history_text(state)}\n"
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
    graph.add_node("memory_postprocess", memory_postprocess_node)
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
        {"researcher": "researcher", "memory_postprocess": "memory_postprocess", END: END}
    )
    graph.add_edge("observer", END)
    graph.add_edge("data_researcher", END)
    graph.add_edge("chatbot", END)
    graph.add_edge("memory_postprocess", END)
    return graph.compile(checkpointer=InMemorySaver())


def stream_answer(request: str, thread_id: str = "web-1", graph=None):
    """流式产出最终回答的 token（跳过总指挥/评审/工具结果）。"""
    graph = graph or build_multiagent()
    config = {"configurable": {"thread_id": thread_id}}
    for event in graph.stream(
        {"request": request, "retry_count": 0},
        config=config,
        stream_mode="messages",
        subgraphs=True,   # 透传 create_agent 子图的流（研究员等）
    ):
        inner = event[1]
        msg, meta = inner[0], inner[1]
        node = meta.get("langgraph_node", "")
        if node in ("supervisor", "reviewer"):
            continue  # 跳过路由/评审的内部消息
        if getattr(msg, "type", "") == "tool":
            continue  # 跳过工具结果
        if getattr(msg, "content", ""):
            yield msg.content
