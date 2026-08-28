"""专家 Agent 定义：工具 + create_agent 创建。

本文件只负责"有哪些工具、怎么构建每个专家 Agent"，
不涉及 LangGraph 图的节点编排（那些在 multiagent.py）。
"""

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek

from starforge.config import settings
from starforge.astronomy import plan_observation
from starforge.cache import cache_get, cache_set, semantic_get, semantic_set
from starforge.memory import save_research, search_research
from starforge.middleware.logger import log_model_call, tool_monitor
from starforge.middleware.safety import safety_middleware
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


SEARCH_LIMIT = 6  # 每次问答最多允许的搜索类工具调用次数


def _build_middleware(enable_search: bool):
    """构建中间件链。搜索版 agent 加工具调用次数限制（防无限搜索拖慢响应）。"""
    base = [safety_middleware, tool_monitor, log_model_call]
    if not enable_search:
        return base
    # exit_behavior="continue"：超限后 block 该工具并注入"调用超限"错误，让模型
    # 基于已有资料生成最终回答（"end"会直接跳结束，跳过生成回答导致无输出、supervisor 反复路由）
    return [
        ToolCallLimitMiddleware(tool_name="search_web", run_limit=SEARCH_LIMIT, exit_behavior="continue"),
        ToolCallLimitMiddleware(tool_name="fetch_web_page", run_limit=SEARCH_LIMIT, exit_behavior="continue"),
        *base,
    ]


# ========== 研究员专家工具 ==========

@tool
def search_web(query: str) -> str:
    """在互联网上搜索给定查询，返回相关网页的标题、链接和摘要。

    内部按顺序尝试 Firecrawl → Tavily → 博查，配额不足时自动切换。
    语义缓存：与历史搜索同义的问题（如"太阳的东升西落"/"太阳的起落"）直接复用结果，省 API 配额。"""
    cached = semantic_get(query)
    if cached is not None:
        return cached
    provider = FallbackProvider([
        FirecrawlProvider(settings.firecrawl_api_key),
        TavilyProvider(settings.tavily_api_key),
        BochaProvider(settings.bocha_api_key),
    ])
    try:
        results = provider.search(query)
        text = "\n".join(f"- {r.title}: {r.url}\n{r.content}" for r in results)
        semantic_set(query, text, ttl=3600)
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


def build_researcher(enable_search: bool = True):
    """构建研究员 agent。enable_search=False 为记忆回答版（无搜索工具，高置信命中记忆时用）。"""
    model = _build_llm()
    tools = [search_web, fetch_web_page] if enable_search else []
    search_note = (
        "## 搜索决策（动手前先判断）\n"
        "- 若问题要最新/实时信息（新闻、最新进展、实时数据、当前状态）→ 搜索\n"
        "- 若长期记忆中已充分覆盖该问题且非时效性（静态知识、已研究过的主题）→ 直接用长期记忆回答，不要调用搜索工具\n"
        "- 记忆不足、需要确认最新数据、或问题指向最新动态 → 搜索\n"
        "确定需要搜索时：**第一次调用 search_web 的 query 必须用用户的原始问题（不要改写）**，"
        "之后可补充更具体的搜索词，再用搜索工具收集真实资料，"
        "达到工具调用最大限制后，依据已经搜索到的内容回答用户问题，"
    ) if enable_search else (
        "长期记忆已充分覆盖该主题，直接基于长期记忆组织回答，不要联网搜索；"
        "来源一律标注'长期记忆'或省略。禁止编造任何具体来源"
        "（如'XX大学档案''XX媒体'等），记忆库里没有的具体来源绝不虚构。"
    )
    return create_agent(
        model=model,
        tools=tools,
        middleware=_build_middleware(enable_search),
        system_prompt=(
            "你是 StarForge 太空研究员专家。用户会提出太空/天文问题，"
            "请给文章起一个有深度的名字"
            + search_note
            + "输出一份**格式完整、结构规范、内容丰富、报告详细**的 Markdown 调研报告。\n\n"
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
        middleware=[safety_middleware, tool_monitor, log_model_call],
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
        middleware=_build_middleware(True),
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
        middleware=[safety_middleware, tool_monitor, log_model_call],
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
        middleware=[safety_middleware, tool_monitor, log_model_call],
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

def build_science_teacher(enable_search: bool = True):
    """构建科普讲师。enable_search=False 为记忆回答版（无搜索工具，高置信命中记忆时用）。"""
    model = _build_llm()
    tools = [search_web, fetch_web_page] if enable_search else []
    flow = (
        "0. 先判断：若长期记忆已覆盖这个概念且非时效性 → 直接基于记忆讲故事，不要调用搜索工具；\n"
        "   若需最新资料或记忆不足 → 先用 search_web 搜索，**第一次 query 用用户的原始问题（不要改写）**，再搜准确资料（原理/数据/最新认知），摘要不够用 fetch_web_page 抓原文\n"
    ) if enable_search else (
        "0. 长期记忆已充分覆盖这个概念，直接基于记忆讲故事，不要联网搜索。\n"
        "不要编造来源；来源一律标注'长期记忆'或省略，禁止虚构具体机构/文献/媒体。\n"
    )
    return create_agent(
        model=model,
        tools=tools,
        middleware=_build_middleware(enable_search),
        system_prompt=(
            "你是 StarForge 天文科普讲师，擅长用讲故事的方式讲清科学概念。\n\n"
            "## 工作流程：\n"
            + flow
            + "2. 把科学概念改编成一个小故事/寓言：故事的情节结构要能体现概念的内在机制\n"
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

def build_celebrity(enable_search: bool = True):
    """构建名人传记 agent。enable_search=False 为记忆回答版（无搜索工具，高置信命中记忆时用）。"""
    model = _build_llm()
    tools = [search_web, fetch_web_page] if enable_search else []
    flow = (
        "0. 先判断：若长期记忆已覆盖这位人物且非时效性 → 直接基于记忆介绍，不要调用搜索工具；\n"
        "   若记忆不足 → 先用 search_web 搜索，**第一次 query 用用户的原始问题（不要改写）**，再搜这位人物（生平/关键成就/代表贡献），信息不足用 fetch_web_page 抓原文\n"
    ) if enable_search else (
        "0. 长期记忆已充分覆盖这位人物，直接基于记忆介绍，不要联网搜索。\n"
        "来源一律标注'长期记忆'或省略，禁止编造任何具体来源"
        "（如'XX大学档案''XX纪录片'等），记忆库里没有的来源绝不虚构。\n"
    )
    return create_agent(
        model=model,
        tools=tools,
        middleware=_build_middleware(enable_search),
        system_prompt=(
            "你是 StarForge 天文人物传记专家，介绍天文学家、宇航员、科学家。\n\n"
            "## 工作流程：\n"
            + flow
            + "2. 输出一份结构清晰的传记介绍\n\n"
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
researcher_agent_memory = build_researcher(enable_search=False)
observer_agent = build_observer()
data_researcher_agent = build_data_researcher()
science_teacher_agent = build_science_teacher()
science_teacher_agent_memory = build_science_teacher(enable_search=False)
celebrity_agent = build_celebrity()
celebrity_agent_memory = build_celebrity(enable_search=False)
memory_creator_agent = build_memory_creator()
memory_updater_agent = build_memory_updater()
