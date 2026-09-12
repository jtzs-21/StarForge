"""证据门控：把"回答有没有真实来源"从提示词里的祈使句变成可判定的状态位。

**为什么需要——这是本项目实测到的自我强化失败环**：

  1. 研究员一次没联网（搜索失败、或模型自信地直接答），产出一篇无来源的报告；
  2. memory_postprocess 只看"内容值不值得存"，不看来源 → extract_memories 提炼 → 落库；
  3. 下次同类问题 semantic_score ≥ 0.7 命中 → memory_high=True → 走**禁用搜索**的
     researcher_agent_memory；
  4. 它又产出无来源内容 → 又落库。

一次没联网的回答，会把系统永久锁进"这一类问题不再联网"的模式。真实事故：新疆观星
那条记忆被反复引用，用户拿到的是过期数据（该主题已整体删除）。

**门控只做两件事，都是确定性的**（无 LLM、不触网、可离线单测）：
  - 判定 evidence_ok 写进 state，供前端展示、评测断言、日志追溯；
  - 不许无来源的回答沉淀进长期记忆 —— 截断上面第 2 步，环路就断了。

**它不重跑生成**。重跑会重新联网（20~30s，用户等待翻倍），且已流出的 token 收不回
（评审因此降级为只出建议，见 multiagent.reviewer_node 的说明）。门控是"拦住坏数据",
不是"生成更好的数据"——后者属于阶段 2b 的有界重规划。
"""

import logging

from starforge.extraction import harvest_sources
from starforge.tools.contract import is_failure

logger = logging.getLogger(__name__)

# 能提供外部证据的工具。分两类只为日志好读：
# web 类要联网（可能失败），api 类打 NASA / 本地天文计算（确定性）。
WEB_TOOLS = frozenset({"search_web", "fetch_web_page"})
API_TOOLS = frozenset({"nasa_apod", "nasa_neo", "observe_sky"})
EVIDENCE_TOOLS = WEB_TOOLS | API_TOOLS

# 需要外部证据才允许沉淀的路由。
# teach / person **不门控**：它们的提示词允许讲既有知识，且记忆模式下明确允许
# 来源标注为"长期记忆"——追究外部来源会把这两条路由正常的行为判成失败。
# chat 更不需要（闲聊没有事实主张）。
EVIDENCE_ROUTES = frozenset({"research", "observe", "data"})


def tool_names_from_messages(messages) -> list[str]:
    """从 agent.invoke 返回的 messages 里取**成功**的工具名（去重、保序）。

    两条过滤，各挡一种"假的证据"：
    - 只认 type=="tool"，不碰 AIMessage 的 tool_calls —— 那是"想调用"，
      可能被 ToolCallLimitMiddleware 拦下，压根没取到数据；
    - 跳过失败的调用（见 tools/contract）—— 搜索全挂也是"调用过搜索"，
      把它算作证据，模型编造的来源就会落库，正是门控最该拦的一种。
    """
    out: list[str] = []
    for m in messages or []:
        if getattr(m, "type", "") != "tool":
            continue
        name = getattr(m, "name", "") or ""
        if not name or name in out:
            continue
        if is_failure(getattr(m, "content", "") or ""):
            logger.info("[evidence] 工具 %s 本轮失败，不计入证据", name)
            continue
        out.append(name)
    return out


def assess(*, route: str, memory_high: bool, tool_names, answer: str) -> tuple[bool, str]:
    """判定证据是否充分。返回 (ok, 理由)，理由会进日志和前端提示，故写成中文人话。

    判定优先级（宽松优先，宁可放过也不误判"无证据"）：
      1. 不需证据的路由 / 记忆版回答 → 直接通过；
      2. 调过数据工具 → 通过（这是最强的信号：真去取过数据）；
      3. 只列了来源没调工具 → 也通过（少见；RAG 兜底场景）；
      4. 两者皆无 → 不通过。
    """
    if route not in EVIDENCE_ROUTES:
        return True, f"路由 {route or '?'} 不要求外部来源"

    if memory_high:
        # 记忆版 agent 没有搜索工具，按定义不可能有工具调用；它的来源就是长期记忆
        # （提示词要求标注"长期记忆"，那种标注本来就不是 URL，抓不到）
        return True, "高置信命中长期记忆，来源为记忆库"

    used = [t for t in (tool_names or []) if t in EVIDENCE_TOOLS]
    sources = harvest_sources(answer)

    if used and sources:
        return True, f"调用 {'/'.join(used)}，报告列出 {len(sources)} 条来源"
    if used:
        return True, f"调用 {'/'.join(used)}（报告未单列来源清单）"
    if sources:
        return True, f"报告列出 {len(sources)} 条来源（无工具调用记录）"
    return False, "未调用任何数据工具，报告也未列出任何来源——内容没有外部依据"
