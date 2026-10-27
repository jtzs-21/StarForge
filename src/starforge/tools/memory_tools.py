"""记忆工具（LangChain @tool 定义）：长期记忆读写。"""

import asyncio
import contextvars
import logging

from langchain_core.tools import tool

from starforge.sources.memory import (
    list_by_topic,
    list_topics,
    save_research,
    search_research,
)

logger = logging.getLogger("starforge")

# 当前请求的用户范围。专家是**按名字预先构建**的（模块级单例），没法把 user_id 绑进
# 工具闭包；而个人记忆必须按用户隔离，否则会读到别人的记忆。
# team_node 在跑团队之前设置、跑完复位 —— asyncio 的任务会继承当时的 context，安全。
_USER_SCOPE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "sf_memory_user", default="")

# list 最多列几个主题：66 个主题全列出来也是噪音，够它认出方向就行。
_LIST_CAP = 20


def set_memory_user(user_id: str) -> contextvars.Token:
    """把本轮请求的用户设进上下文，返回的 token 用于复位。"""
    return _USER_SCOPE.set((user_id or "").strip())


def reset_memory_user(token: contextvars.Token) -> None:
    try:
        _USER_SCOPE.reset(token)
    except ValueError:
        # 跨 context 复位（例如在另一个任务里收尾）会抛，忽略即可
        pass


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
async def memory(command: str, path: str = "", query: str = "", limit: int = 6) -> str:
    """个人长期记忆库（**只读**）。别凭空假设库里有什么，先查。

    用法（挑一个 command）：
      - "list"                    列出记忆主题及条数（相当于 ls）
      - "search" + `query`        语义检索最相关的几条（**主用法**，相当于 grep）
      - "view" + `path`           读某个主题下的条目（path 必须与 list 里的名字一字不差）

    Args:
        command: list / search / view
        path: view 时的主题名
        query: search 时的问题或关键词
        limit: 最多返回几条（默认 6）
    """
    # ⚠️ 必须是 async：同步工具会在**线程池**里执行，`ContextVar` 不会跟过去，
    # 用户范围读到空值 → 这个工具永远返回"无相关记忆"（静默失效）。
    uid = _USER_SCOPE.get().strip()
    if not uid:
        logger.warning("[memory] memory 工具缺少用户范围，已拒绝访问")
        return "无相关记忆"
    limit = max(1, min(int(limit or 6), 12))

    if command == "list":
        topics = await asyncio.to_thread(list_topics, user_id=uid)
        if not topics:
            return "记忆库是空的"
        lines = [f"- {t.get('topic') or '（无主题）'}（{t.get('count')} 条）"
                 for t in topics[:_LIST_CAP]]
        if len(topics) > _LIST_CAP:
            lines.append(f"（共 {len(topics)} 个主题，这里只列前 {_LIST_CAP} 个；"
                         "用 search 更准）")
        return "记忆主题：\n" + "\n".join(lines)

    if command == "view":
        if not path.strip():
            return "view 需要 path（主题名，先用 list 看有哪些）"
        data = await asyncio.to_thread(list_by_topic, path.strip(), limit, uid)
        memories = data.get("memories") or []
        if not memories:
            return f"主题「{path}」下没有记忆。先用 list 看看确切的主题名，或用 search 检索"
        body = "\n".join(f"- {(m.get('text') or '').strip()}" for m in memories)
        if data.get("sources"):
            body += "\n\n来源：\n" + "\n".join(f"- {u}" for u in data["sources"][:6])
        return f"主题「{path}」（{len(memories)} 条）：\n{body}"

    if command == "search":
        if not query.strip():
            return "search 需要 query"
        hits = await asyncio.to_thread(
            search_research, query.strip(), user_id=uid, min_score=0.6, limit=limit)
        if not hits:
            return "无相关记忆"
        lines = []
        for h in hits:
            text = (h["entity"].get("text") or "").strip()
            topic = (h["entity"].get("topic") or "").strip()
            if text:
                lines.append(f"- {text}" + (f"（主题：{topic}）" if topic else ""))
        return "\n".join(lines) or "无相关记忆"

    return '未知 command。只支持 "list" / "search" / "view"'
