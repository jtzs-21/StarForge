"""记忆工具（LangChain @tool 定义）：长期记忆读写。"""

import asyncio
import logging

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from starforge.orchestration.runcontext import TeamContext
from starforge.sources.memory import save_research, search_research

logger = logging.getLogger("starforge")


@tool
def memory_save(content: str, topic: str = "auto") -> str:
    """将内容存入长期记忆库。topic 用于标识记忆主题。"""
    written = save_research(topic, content)
    if written:
        logger.info("[memory] 已沉淀 %d 条（主题「%s」）", written, topic)
    else:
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


@tool
async def personal_memory_search(query: str, runtime: ToolRuntime[TeamContext]) -> str:
    """查这位用户自己的长期记忆（设备/偏好/以前问过的结论）；话题背景已随任务给出，别重复查。"""
    uid = (getattr(runtime.context, "user_id", "") or "").strip()
    if not uid:
        # 宁可查不到，也不要无范围地读别人的记忆
        logger.warning("[memory] personal_memory_search 缺少用户范围，已拒绝检索")
        return "无相关记忆"
    hits = await asyncio.to_thread(
        search_research, query, user_id=uid, min_score=0.6, limit=4)
    if not hits:
        return "无相关记忆"
    lines = []
    for h in hits:
        text = (h["entity"].get("text") or "").strip()
        topic = (h["entity"].get("topic") or "").strip()
        if text:
            lines.append(f"- {text}" + (f"（主题：{topic}）" if topic else ""))
    return "\n".join(lines) or "无相关记忆"
