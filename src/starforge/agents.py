"""专家 Agent 定义：工具 + create_agent 创建。

本文件只负责"有哪些工具、怎么构建每个专家 Agent"，
不涉及 LangGraph 图的节点编排（那些在 multiagent.py）。
"""

import httpx
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek

from starforge.config import settings
from starforge.astronomy import plan_observation
from starforge.cache import cache_get, cache_set
from starforge.memory import save_research, search_research
from starforge.nasa import apod, neo_browse
from starforge.tools.fetch import fetch_text
from starforge.tools.search import BochaProvider, FallbackProvider, FirecrawlProvider, TavilyProvider


def _build_llm() -> ChatDeepSeek:
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0.3,
        http_client=httpx.Client(trust_env=False),
    )


# ========== 研究员专家工具 ==========

def _is_same_question(last_query: str, query: str) -> bool:
    """用 LLM 判断两个查询是否在问同一个东西（仅措辞/用词不同，语义相同）。

    用于复用最近搜索：用户换说法（如"月球"/"月亮"）问同一主题时直接返回缓存。
    时效性追问（最新/动态）视为不同问题。判断失败默认 False（重新搜索，安全）。
    """
    try:
        llm = _build_llm()
        resp = llm.invoke(
            "判断下面两个问题是否在问同一个东西（只是措辞或用词不同，语义相同）。\n"
            f"问题1：{last_query}\n"
            f"问题2：{query}\n"
            "注意：如果问题2 在追问最新动态/更新/新变化，视为不同问题。\n"
            "只输出 yes 或 no"
        )
        return resp.content.strip().lower() == "yes"
    except Exception:
        return False


@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。

    内部按顺序尝试 Firecrawl → Tavily → 博查，配额不足时自动切换。结果缓存 1 小时；
    若与最近一次搜索是同一问题（仅措辞不同），直接复用上次结果，省 API 配额。"""
    key = f"search:{query}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    # 语义判断：与最近一次搜索同义则复用（用户换说法问同一主题）
    last = cache_get("search:last")
    if last and last.get("query") != query and _is_same_question(last["query"], query):
        return last["result"]
    provider = FallbackProvider([
        FirecrawlProvider(settings.firecrawl_api_key),
        TavilyProvider(settings.tavily_api_key),
        BochaProvider(settings.bocha_api_key),
    ])
    try:
        results = provider.search(query)
        text = "\n".join(f"- {r.title}: {r.url}\n{r.content}" for r in results)
        cache_set(key, text, ttl=3600)
        cache_set("search:last", {"query": query, "result": text}, ttl=3600)
        return text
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


# ========== 观星专家工具 ==========

@tool
def observe_sky(target: str, location: str = "北京") -> str:
    """生成观星观测计划：给定天体名（如木星/天狼星）和地点（如上海），返回最佳观测时间和方位。结果缓存 1 小时。"""
    key = f"obs:{target}:{location}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = plan_observation(target, location)
        cache_set(key, text, ttl=3600)
        return text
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


# ========== 数据研究员专家工具 ==========

@tool
def nasa_apod(date: str = "") -> str:
    """获取 NASA 每日天文图片（APOD）的标题、说明和链接。结果缓存 24 小时。"""
    key = f"nasa:apod:{date}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    text = apod(date)
    cache_set(key, text, ttl=86400)
    return text


@tool
def nasa_neo(limit: int = 5) -> str:
    """获取近地天体（小行星）的结构化数据：名称、直径、是否危险。结果缓存 24 小时。"""
    key = f"nasa:neo:{limit}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    text = neo_browse(limit)
    cache_set(key, text, ttl=86400)
    return text


def build_data_researcher():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[nasa_apod, nasa_neo, search_web],
        system_prompt=(
            "你是 StarForge 航天数据研究员专家，负责为用户提供权威、准确的航天数据。\n\n"
            "## 你的工具与使用时机：\n"
            "- nasa_apod：用户想看 NASA 每日天文图片（APOD），或问'今天的太空图'时调用\n"
            "- nasa_neo：用户问小行星/近地天体/潜在危险天体时调用，返回名称、直径、危险度\n"
            "- search_web：用户的问题 NASA 工具覆盖不到时（背景/历史/最新动态），用它补充搜索\n\n"
            "## 输出规则：\n"
            "1. 优先用 NASA 工具返回的**原始结构化数据**，数据比措辞重要\n"
            "2. 数据用清晰列表或 Markdown 表格呈现，关键数字不省略\n"
            "3. 每个数据点标注来源（NASA APOD / NASA NEO / 搜索结果）\n"
            "4. 若 NASA 工具没数据，明确说明，再用搜索补充，不编造\n"
            "5. 回答简洁准确，面向想快速获取数据的用户，不做冗余铺垫"
        ),
    )


# ========== 记忆子 Agent 工具 ==========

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


# ========== 知识科普专家（讲故事式） ==========

def build_science_teacher():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[search_web, fetch_web_page],
        system_prompt=(
            "你是 StarForge 天文科普讲师，擅长用讲故事的方式讲清科学概念。\n\n"
            "## 工作流程：\n"
            "1. 先用 search_web 搜索这个概念的准确资料（原理/数据/最新认知），"
            "摘要不够用 fetch_web_page 抓原文\n"
            "2. 把科学概念改编成一个小故事/寓言：故事的情节结构要能体现概念的内在机制\n"
            "3. 故事全程不出现概念名和术语，结尾才让人恍然大悟\n"
            "4. 故事后附【科学原理解析】：用准确术语把概念讲清楚\n"
            "5. 附 1 个检验问题帮读者确认理解\n\n"
            "## 写作规则：\n"
            "- 故事 500-1000 字，面向成人，隐喻用职场/科技/日常生活\n"
            "- 科学原理必须准确（基于搜索资料，不编造）\n"
            "- 调用工具静默执行，只在最后输出完整内容"
        ),
    )


# ========== 名人介绍专家 ==========

def build_celebrity():
    model = _build_llm()
    return create_agent(
        model=model,
        tools=[search_web, fetch_web_page],
        system_prompt=(
            "你是 StarForge 天文人物传记专家，介绍天文学家、宇航员、科学家。\n\n"
            "## 工作流程：\n"
            "1. 先用 search_web 搜索这位人物（生平/关键成就/代表贡献），"
            "信息不足用 fetch_web_page 抓原文\n"
            "2. 输出一份结构清晰的传记介绍\n\n"
            "## 输出格式：\n"
            "# {人物名}（{生卒年/时代}）\n"
            "> {一句话定位：他是谁、因什么闻名}\n\n"
            "## 生平简介\n"
            "- 出生/成长背景\n\n"
            "## 主要成就\n"
            "- 按重要性列出，每项标注来源\n\n"
            "## 影响与评价\n"
            "- 对天文学/航天的影响\n\n"
            "## 📚 来源\n"
            "- 每个来源一行\n\n"
            "## 写作规则：\n"
            "1. 事实基于搜索资料，不编造\n"
            "2. 调用工具静默执行，只在最后输出完整内容"
        ),
    )


# Agent 单例（模块加载时构建一次，复用）
researcher_agent = build_researcher()
observer_agent = build_observer()
data_researcher_agent = build_data_researcher()
science_teacher_agent = build_science_teacher()
celebrity_agent = build_celebrity()
memory_creator_agent = build_memory_creator()
memory_updater_agent = build_memory_updater()
