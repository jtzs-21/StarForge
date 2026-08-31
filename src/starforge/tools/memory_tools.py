"""记忆工具（LangChain @tool 定义）：长期记忆读写。

记忆存储在 memory.py，这里是 agent 可调用的工具层。
"""

from langchain_core.tools import tool

from starforge.memory import save_research, search_research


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
