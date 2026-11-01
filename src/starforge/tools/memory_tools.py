"""记忆工具（LangChain @tool 定义）：长期记忆读写。"""

import asyncio
import contextvars
import logging

from langchain_core.tools import tool

from starforge.sources.memory import save_research, search_research

logger = logging.getLogger("starforge")

# 当前请求的用户范围。专家是**按名字预先构建**的（模块级单例），没法把 user_id 绑进
# 工具闭包；而个人记忆必须按用户隔离，否则会读到别人的记忆。
# team_node 在跑团队之前设置、跑完复位 —— asyncio 的任务会继承当时的 context，安全。
_USER_SCOPE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "sf_memory_user", default="")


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
async def personal_memory_search(query: str) -> str:
    """查**这位用户自己的**长期记忆（个人情况、观测设备、偏好、以前问过的结论）。

    什么时候该用：任务背景里**没有**用户本人的事实，而回答又依赖它 ——
    用户说"我 / 我的 / 以前 / 上次 / 我之前说过"，或者要按他的设备、所在地、
    习惯给建议。别凭空假设用户的设备或条件。

    什么时候别用：只是想补**话题性资料**。那类背景通常已经随任务给过几条最相关的
    记忆，把同样的东西再查一遍等于白花一次工具往返（2~4 秒）；背景里已有的结论
    直接引用即可。

    范围只限这位用户，不联网；一次就够，别为同一件事连查几次。
    查不到会返回「无相关记忆」，据此再决定要不要向用户确认，不要编。
    """
    uid = _USER_SCOPE.get().strip()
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
