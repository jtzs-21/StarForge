import json
import operator
from typing import Annotated, TypedDict

import httpx
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from starforge.config import settings
from starforge.astronomy import plan_observation
from starforge.memory import load_profiles, save_profile, save_research, search_research
from starforge.nasa import apod, neo_browse
from starforge.tools.fetch import fetch_text
from starforge.tools.search import BochaProvider, FallbackProvider, FirecrawlProvider, TavilyProvider


class AgentState(TypedDict):
    request: str
    next: str
    answer: str
    review_pass: bool
    review_comment: str
    retry_count: int
    memory_hits: int
    save_type: str
    profiles: list
    summary: str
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
    parts = []
    if state.get("summary"):
        parts.append(f"【之前的对话摘要】{state['summary']}")
    if state.get("conversation"):
        parts.append("\n".join(state["conversation"]))
    return f"\n\n以下是之前的对话历史，请结合上下文理解用户意图：\n" + "\n".join(parts) if parts else ""


# ========== 研究员专家：完整的 Agent（有搜索工具）==========

@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。

    内部按顺序尝试 Firecrawl → Tavily，配额不足时自动切换。"""
    provider = FallbackProvider([
        FirecrawlProvider(settings.firecrawl_api_key),
        TavilyProvider(settings.tavily_api_key),
        BochaProvider(settings.bocha_api_key),
    ])
    try:
        results = provider.search(query)
        return "\n".join(f"- {r.title}: {r.url}\n{r.content}" for r in results)
    except Exception as exc:
        return f"搜索失败：{exc}。请基于已知知识回答，不要编造。"



@tool
def fetch_web_page(url: str) -> str:
    """打开给定网页 URL，提取正文全文。搜索摘要不够用时，用它获取原文细节。"""
    try:
        return fetch_text(url)
    except Exception as exc:
        return f"抓取失败：{exc}"


def build_researcher():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[search_web, fetch_web_page],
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
            "7. 搜索摘要信息不足时（需要具体数据/原文细节），用 fetch_web_page 打开来源网页抓取全文补充\n"
            "8. 调用搜索/抓取工具时静默执行，不要输出'我来搜索/让我搜索'等过程性文字，只在最后一次性输出完整报告"
        ),
    )


researcher_agent = build_researcher()


def researcher_node(state: AgentState) -> dict:
    """研究员专家：先查长期记忆（命中引用），再研究，研究完存结论。"""
    history = "\n".join(state.get("conversation", []))
    profiles = load_profiles()
    profile_text = "、".join(f"{p['key']}={p['value']}" for p in profiles) if profiles else ""

    # 用户显式询问历史（去年/以前/之前/很久）时，才检索超过 30 天的旧记忆
    _asks_old = any(w in state["request"] for w in ("去年", "以前", "之前", "很久", "上次", "历史"))
    memories = search_research(state["request"], include_old=_asks_old)
    memory_text = "\n".join(
        f"- {m['entity'].get('text', '')}" for m in memories
    ) if memories else "（无相关记忆）"

    result = researcher_agent.invoke(
        {"messages": [
            {"role": "system", "content": (
                ("以下是与用户相关的画像（L3），回答时结合：\n" + profile_text + "\n")
                if profile_text else ""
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

    return {"answer": answer, "memory_hits": len(memories), "conversation": [f"助手：{answer}"]}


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
    return {"answer": answer, "conversation": [f"助手：{answer}"]}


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
    return {"answer": answer, "conversation": [f"助手：{answer}"]}


# ========== 闲聊专家：无工具 ==========

def chatbot_node(state: AgentState) -> dict:
    llm = _build_llm()
    profiles = load_profiles()
    profile_text = "、".join(f"{p['key']}={p['value']}" for p in profiles) if profiles else ""
    resp = llm.invoke(
        f"你是友好的太空闲聊助手。请轻松地回答：{state['request']}"
        f"{_history_text(state)}"
        + (f"\n(已知用户画像：{profile_text}，回答可结合)" if profile_text else "")
    )
    return {"answer": resp.content.strip(), "conversation": [f"助手：{resp.content.strip()}"]}


# ========== 评审专家 ==========

def reviewer_node(state: AgentState) -> dict:
    llm = _build_llm()
    prompt = (
        "你是评审专家。检查研究回答：内容是否充分、是否有依据和来源。\n"
        f"回答：{state['answer']}\n"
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
    """记忆后处理：LLM 判断是新增、更新还是跳过。"""
    llm = _build_llm()
    old_memories = search_research(state["request"], limit=1)
    old_text = old_memories[0]["entity"].get("text", "") if old_memories else ""

    prompt = (
        "你是记忆管理员。判断以下对话是否值得存入长期记忆。\n"
        f"用户请求：{state['request']}\n"
        f"助手回答：{state['answer']}\n"
        f"已有相关记忆：{old_text or '无'}\n\n"
        "判断标准：\n"
        "1. 有长期价值的信息（研究结论/用户偏好/知识/关键词触发）→ 值得存\n"
        "2. 短时效信息（日期/时间相关）、无意义闲聊 → 不存\n\n"
        "3. 若跟以上标准无关，则自行判断是否应该存"
        "判断类型：\n"
        "- skip：不值得存（闲聊/短时效/无价值）\n"
        "- new：全新话题，无旧记忆\n"
        "- update：已有相关记忆，新内容更详细\n\n"
        "另外，从对话中提取用户画像（L3）——用户主动透露的持久个人信息：\n"
        "- 家乡/居住地（如'我在武汉/我住在上海'）\n"
        "- 兴趣/职业/身份（如'我是天文爱好者'）\n"
        "- 长期偏好（如'我喜欢用望远镜观测'）\n"
        "- 不含：一次性消息、临时状态、与用户无关的知识\n"
        '输出 JSON：{"save_type": "skip/new/update", "topic": "主题名（简短，5-15字）", '
        '"profiles": [{"key": "家乡", "value": "武汉"}]}\n'
        "profiles 无提取到时为空数组 []。"
        "只输出 JSON"
    )
    resp = llm.invoke(prompt)
    data = json.loads(_extract_json(resp.content))
    return {
        "save_type": data.get("save_type", "skip"),
        "profiles": data.get("profiles", []),
    }


@tool
def memory_save(content: str, topic: str = "auto") -> str:
    """将内容存入长期记忆库。topic 用于标识记忆主题。"""
    save_research(topic, content)
    return f"已存入「{topic}」"


@tool
def memory_search(query: str) -> str:
    """检索长期记忆。"""
    hits = search_research(query)
    if not hits:
        return "无相关记忆"
    return "\n".join(h["entity"].get("text", "") for h in hits)


def build_memory_creator():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[memory_save],
        system_prompt=(
            "你是记忆创建专家。根据内容类型决定如何处理并存入记忆：\n"
            "- 研究报告：压缩成精炼摘要，务必保留：核心结论、关键数据、重要发现、来源信息；能覆盖问题即可，不过度展开\n"
            "- 用户偏好（位置/兴趣/习惯）：直接提取关键信息（一句话）\n"
            "- 其他知识：提取核心要点（1-3句话）\n"
            "处理完后调用 memory_save(content=处理后内容, topic=主题) 工具存入记忆库。"
        ),
    )


def build_memory_updater():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[memory_save, memory_search],
        system_prompt=(
            "你是记忆更新专家。用户会给你旧记忆和新内容。\n"
            "根据内容类型决定如何合并：\n"
            "- 研究报告：合并摘要，保留旧记忆的重要信息+新内容的补充。务必保留：核心结论、关键数据、重要发现、来源信息；能覆盖问题即可，不过度展开\n"
            "- 用户偏好：直接替换（新值覆盖旧值）\n"
            "- 其他知识：追加或合并成更完整的版本\n"
            "合并完后调用 memory_save(content=合并后内容, topic=主题) 工具覆盖存入记忆库。"
        ),
    )


memory_creator_agent = build_memory_creator()
memory_updater_agent = build_memory_updater()


def memory_creator_node(state: AgentState) -> dict:
    """记忆创建：调 memory_creator_agent 存入新记忆（topic 由 Agent 自己生成）。"""
    memory_creator_agent.invoke(
        {"messages": [
            {"role": "user", "content": f"请将以下内容存入记忆库（topic 由你根据内容生成）：\n\n{state['answer']}"},
        ]}
    )
    return {} 


def memory_updater_node(state: AgentState) -> dict:
    """记忆更新：调 memory_updater_agent 合并新旧记忆（topic 由 Agent 自己生成）。"""
    old = search_research(state["request"], limit=1)
    old_text = old[0]["entity"].get("text", "") if old else "无"
    old_topic = old[0]["entity"].get("topic", "") if old else ""
    memory_updater_agent.invoke(
        {"messages": [
            {"role": "user", "content": (
                f"旧记忆：{old_text}\n\n新内容：{state['answer']}\n\n"
                f"合并后调用 memory_save 工具存入记忆库。topic 参数必须填「{old_topic}」——这是旧记忆的主题，用于覆盖更新，禁止生成新主题。"
            )},
        ]}
    )
    return {} 


def profile_updater_node(state: AgentState) -> dict:
    """用户画像（L3）：把 postprocess 提取的画像写入 SQLite。"""
    for p in state.get("profiles", []):
        if isinstance(p, dict) and p.get("key") and p.get("value"):
            save_profile(p["key"], p["value"])
    return {}


def route_after_memory_postprocess(state: AgentState) -> str:
    """记忆路由：返回 new/update 让 path_map 映射到节点，skip→END。"""
    save_type = state.get("save_type", "skip")
    if save_type in ("new", "update"):
        return save_type
    return END


# ========== 对话摘要 ==========

SUMMARY_THRESHOLD = 10  # 达到 10 轮对话触发摘要


def summarize_node(state: AgentState) -> dict:
    """对话摘要：达到 10 轮时，把历史压缩成摘要，保留最近一轮对话。"""
    conv = state.get("conversation", [])
    turns = sum(1 for c in conv if c.startswith("用户："))
    if turns < SUMMARY_THRESHOLD:
        return {}
    recent = conv[-2:]  # 保留最近一轮（用户+助手）
    old = state.get("summary", "")
    llm = _build_llm()
    resp = llm.invoke(
        "你是对话摘要助手。把下面这段对话历史压缩成精炼摘要，"
        "保留关键信息、用户偏好、已解决问题的结论：\n"
        f"已有摘要：{old or '（无）'}\n"
        f"对话历史：{chr(10).join(conv)}"
    )
    return {
        "summary": resp.content.strip(),
        "conversation": Overwrite(recent),
    }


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


#path 是 LangGraph 在流式输出时，给每条消息贴的一个“地址标签”，告诉你这条消息是哪一层、哪个节点发出来的。
def build_multiagent():
    graph = StateGraph(AgentState)
    graph.add_node("summarize", summarize_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("chatbot", chatbot_node)
    graph.add_node("observer", observer_node)
    graph.add_node("data_researcher", data_researcher_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("memory_postprocess", memory_postprocess_node)
    graph.add_node("profile_updater", profile_updater_node)
    graph.add_node("memory_creator", memory_creator_node)
    graph.add_node("memory_updater", memory_updater_node)
    graph.add_edge(START, "summarize")
    graph.add_edge("summarize", "supervisor")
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
    graph.add_edge("observer", "memory_postprocess")
    graph.add_edge("data_researcher", "memory_postprocess")
    graph.add_edge("chatbot", "memory_postprocess")
    graph.add_edge("memory_postprocess", "profile_updater")
    graph.add_conditional_edges(
        "profile_updater",
        route_after_memory_postprocess,
        {"new": "memory_creator", "update": "memory_updater", END: END},
    )
    graph.add_edge("memory_creator", END)
    graph.add_edge("memory_updater", END)
    return graph.compile(checkpointer=InMemorySaver())


def _is_process_text(text: str) -> bool:
    """判断是否为研究员工具循环中的过程性文字（非最终报告）。

    create_agent 在调用工具前常输出"我来搜索..."这类过程话，
    这些不是报告内容。保守策略：只跳过明确以过程性动词开头的短句，
    避免误杀报告开头的正常内容。
    """
    stripped = text.strip()
    if len(stripped) > 60:          # 长文本一定是报告正文
        return False
    for prefix in ("我来", "让我", "现在", "我将", "正在", "根据这", "让我继续"):
        if stripped.startswith(prefix):
            return True
    return False


def stream_answer(request: str, thread_id: str = "web-1", graph=None):
    """流式输出各专家的最终回答。

    消息分两类（用 subgraphs 路径区分）：
    - 子图消息（PATH 非空）：研究员/观星/数据的 create_agent 内部输出
      → 过滤工具结果、工具调用请求、过程性短句后放行
    - 主图消息（PATH 空）：闲聊等直接调 LLM 的专家
      → 排除 supervisor/reviewer/memory_postprocess 后放行
    - 记忆子Agent（memory_creator/memory_updater）→ 永远排除

    单条事件异常不影响整体流（try/except 兜底）。
    """

    #开启了父图的 graph.stream(..., stream_mode="messages", subgraphs=True)，
    # LangGraph 的执行运行时（Runtime） 会自动检测并穿透这个内部的 invoke 调用，将其内部产生的流式消息（LLM Token、工具调用等）实时透传出来，
    # 并为它们打上 ('researcher:<run_id>', ...) 这样的路径标签。
    graph = graph or build_multiagent()
    config = {"configurable": {"thread_id": thread_id}}
    _progress_done = set()  # 去重：同一次工具调用只提示一次
    for event in graph.stream(
        {"request": request, "retry_count": 0},
        config=config,
        stream_mode="messages",
        subgraphs=True,
    ):
        try:
            path = event[0]  # tuple：空=主图，非空=子图
            inner = event[1]
            msg = inner[0]
            meta = inner[1] if len(inner) > 1 else {}

            if path:  # 子图消息
                path_str = str(path)
                # 记忆子Agent 永远排除
                if "memory_creator" in path_str or "memory_updater" in path_str:
                    continue
                # 只放行专家子图（研究员/观星/数据）
                if not any(p in path_str for p in ("researcher:", "observer:", "data_researcher:")):
                    continue
                if getattr(msg, "type", "") == "tool":
                    continue
                c = getattr(msg, "content", "") or ""
                # 工具调用 → 输出搜索进度提示（不输出结果正文）
                chunks = getattr(msg, "tool_call_chunks", None) or getattr(msg, "tool_calls", None)
                if chunks:
                    for tc in chunks:
                        name = tc.get("name", "")
                        key = f"{name}:{tc.get('id', '')}"
                        if key in _progress_done:
                            continue
                        _progress_done.add(key)
                        if name == "search_web":
                            yield "\n🔍 正在搜索相关资料…\n"
                        elif name == "fetch_web_page":
                            yield "\n📄 正在读取网页原文…\n"
                    continue
                if not c or _is_process_text(c):
                    continue
                yield c
            else:  # 主图消息（闲聊等直接 LLM 的专家）
                node = meta.get("langgraph_node", "")
                if node in ("summarize", "supervisor", "reviewer", "memory_postprocess", "profile_updater"):
                    continue
                c = getattr(msg, "content", "") or ""
                if c:
                    yield c
        except Exception:
            continue  # 单条事件异常不影响整体
