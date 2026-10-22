"""记忆工具（LangChain @tool 定义）：长期记忆读写。"""

import logging

from langchain_core.tools import tool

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
    return f"已存入「{topic}」{written} 条" if written else f"「{topic}」无新增或更新内容"


@tool
def memory_search(query: str) -> str:
    """检索长期记忆。"""
    hits = search_research(query)
    if not hits:
        return "无相关记忆"
    return "\n".join(h["entity"].get("text", "") for h in hits)
