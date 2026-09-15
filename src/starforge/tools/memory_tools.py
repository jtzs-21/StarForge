"""记忆工具（LangChain @tool 定义）：长期记忆读写。

记忆存储在 memory.py，这里是 agent 可调用的工具层。

**2026-09-12 从 `43da9e7^` 原样取回。** 它曾在 `43da9e7`（剥离 mem0）时随
`memory_creator_agent` / `memory_updater_agent` 一起失宠，又在 `aa143e7`（阶段 8
冗余盘点）被当死代码删除 —— 当时确实死了（没人注册它）。现在两个 agent 回来了，
它跟着复活。

注意它的 `save_research(topic, content)` 走的是**我们自己的** `save_research`，
所以自动继承那边的三道保险（重试 / 返回空补存原文 / flush）。
"""

import logging

from langchain_core.tools import tool

from starforge.sources.memory import save_research, search_research

logger = logging.getLogger("starforge")


@tool
def memory_save(content: str, topic: str = "auto") -> str:
    """将内容存入长期记忆库。topic 用于标识记忆主题。"""
    # **条数日志打在这里，不打在调用方。** `save_research` 的返回值只有这一层
    # 拿得到；上层（`multiagent._run_memory_agent`）隔着一次 LLM agent 调用，
    # 看不到写了几条。历史事故：写入静默失败时调用方照打「已沉淀 5 条」、
    # 数据库里 0 条 —— 日志在骗人。宁可少说，不要谎报。
    written = save_research(topic, content)
    if written:
        logger.info("[memory] 已沉淀 %d 条（主题「%s」）", written, topic)
    else:
        # 0 条**不必然是失败**：mem0 判定这段内容不值得长期记住时也返回 0
        # （闲聊、纯时效的观测计划等），那是正确结果。真失败会有 warning 在上面。
        logger.info("[memory] 未沉淀条目（主题「%s」）—— mem0 判定无可沉淀内容，"
                    "或写入失败（见上方 warning）", topic)
    return f"已存入「{topic}」"


@tool
def memory_search(query: str) -> str:
    """检索长期记忆。"""
    hits = search_research(query)
    if not hits:
        return "无相关记忆"
    return "\n".join(h["entity"].get("text", "") for h in hits)
