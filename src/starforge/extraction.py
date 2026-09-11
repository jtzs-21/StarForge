"""记忆提炼 —— 替代 Mem0 内置的事实抽取。

**为什么必须自己抽**：mem0 2.0.18 的 `_add_to_vector_store` 里
`system_prompt = ADDITIVE_EXTRACTION_PROMPT` 是**硬编码**的，原文写着
"Every piece of memorable information must be captured… Do not let a dominant topic
cause you to miss secondary information"；而调用方传的 `prompt=` **只进 user prompt**，
压不过 system prompt。我们实测的结果：

- 一条新疆观星回答被抽成 14 条，混着"月照97%"（一日时效）、"规划工具无坐标"（执行自述）；
- 对另一些文本直接返回 `{"results": []}`，触发 save_research 的兜底**存了整段原文**；
- 部分中文被翻成英文（"User compiled a research report on the Cancer constellation…"）——
  存的是"用户整理过报告"这件事，不是关于星座的知识。

本模块的做法（参考项目 Giftia 的 `_extract_facts`）：**规则前置 → 一次保守 LLM →
确定性质量过滤 → 硬上限**。核心是那句 `quote` 字段：要求模型给出原文支撑句，
不是原文子串就丢弃——这是最便宜的幻觉闸，不需要额外 LLM 调用。

配合 `save_research(..., infer=False)` 使用：走 mem0 的 verbatim 分支，
那份不可控的提示词再也不会被调用。
"""
import json
import logging
import re

from starforge.config import settings

logger = logging.getLogger("starforge")

MAX_ITEMS = 5          # 单次沉淀的硬上限（宁少勿多）
MIN_TEXT_CHARS = 8     # 短于此不值得独立成条
MAX_TEXT_CHARS = 200   # 长于此说明没提炼，是在抄
MIN_KEEP_CHARS = 80    # 过滤后剩余不足此长度 → 判定"没有可沉淀的内容"
_RULE_MAX = 2          # 规则兜底最多存几条

# 工具执行叙述：写的是"我做了什么"，不是"世界是什么"
_NARRATION_RE = re.compile(
    r"我来|让我|正在|已搜索|根据搜索结果|调用工具|下一步|获取到|抓取|打开网页|搜索一下|我来查"
)
# 时效数据：过了这个时间点就不成立
_EPHEMERAL_RE = re.compile(
    r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日"
    r"|今晚|今夜|明晚|今晨|本周|本月|今日|当天"
    r"|\d{1,2}\s*[:：]\s*\d{2}"
    r"|照明度|月相|高度角|方位角|视直径|中天时间|最佳观赏时间"
)
# Markdown 脚手架：结构标记本身不是知识
_SCAFFOLD_RE = re.compile(r"^\s*(#{1,6}\s|>\s|\||```|~~~|---\s*$|\*\*\*\s*$)")
_URL_RE = re.compile(r"https?://[^\s)\]>，。；、\"']+")
_SOURCE_HEAD_RE = re.compile(r"^\s*#{1,6}\s*📚?\s*来源")

# 保守提炼提示词。与 Giftia 的关键一致处：**允许返回空**、禁止推测、硬上限。
_EXTRACT_PROMPT = """你是记忆提炼器。从下面的中文材料中提炼值得长期记住的条目。

规则：
1. 只提取材料中【明确写出】的事实，不得推测、外推或补全
2. 必须丢弃：时效数据（日期、某天几点、今晚可见、月相、照明度、观测角度）、
   工具执行叙述（"我来搜索/正在联网/根据搜索结果"）、寒暄、与主题无关的旁支
3. 保留：概念定义、机制原理、稳定的物理量与史实、人物生平与成就、历史结论、
   用户主动透露的长期偏好
4. 每条一句话、自洽、脱离上下文也能读懂（不得出现"如上所述/这个/它"等指代）
5. 最多 {max_items} 条，宁少勿多；若没有值得长期记住的内容，返回空数组

只输出 JSON：
{{"items":[{{"text":"条目内容","kind":"knowledge 或 preference","quote":"材料中支撑这句话的原文片段"}}]}}

材料：
{content}"""


def harvest_sources(content: str) -> list[str]:
    """从「## 📚 来源」小节抓 URL。没有该小节时退化为全文抓。

    确定性、无 LLM。修的是"metadata.sources 永远是 []"——实测 142 条记忆里 130 条
    的 sources 为空，因为 memory_save 工具从不传这个参数。
    """
    lines = content.splitlines()
    start = next((i for i, l in enumerate(lines) if _SOURCE_HEAD_RE.match(l)), None)
    # 来源小节到下一个同级/更高级标题为止
    if start is not None:
        block, level = [], len(lines[start]) - len(lines[start].lstrip("#"))
        for l in lines[start + 1:]:
            if l.lstrip().startswith("#"):
                if len(l) - len(l.lstrip("#")) <= level:
                    break
            block.append(l)
        scope = "\n".join(block)
    else:
        scope = content
    seen, out = set(), []
    for url in _URL_RE.findall(scope):
        u = url.rstrip(".,;:）)】》")
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out[:10]


def _prefilter(content: str) -> str:
    """规则前置过滤（无 LLM，离线可用）。返回可交给 LLM 的干净正文。

    这一层不是"锦上添花"——它让规则兜底路径（LLM 不可用时）也能产出可用结果，
    并且显著缩小 LLM 的输入、降低它被时效/叙述内容带跑的概率。
    """
    kept: list[str] = []
    for raw in content.splitlines():
        line = raw.strip()
        if not line or _SCAFFOLD_RE.match(line):
            continue
        if _SOURCE_HEAD_RE.match(line):
            continue
        if _NARRATION_RE.search(line) or _EPHEMERAL_RE.search(line):
            continue
        # 去掉行首的项目符号/序号，保留正文
        kept.append(re.sub(r"^\s*[-*+•]\s*|^\s*\d+[.、)]\s*", "", line))
    return "\n".join(kept).strip()


def _looks_durable(text: str) -> bool:
    """二次网：过完 prefilter 又经 LLM 生成的内容，再查一遍时效/叙述特征。"""
    if len(text) < MIN_TEXT_CHARS or len(text) > MAX_TEXT_CHARS:
        return False
    if _NARRATION_RE.search(text) or _EPHEMERAL_RE.search(text):
        return False
    # 纯指代（"它/这个/上述"开头）脱离上下文读不懂
    return not re.match(r"^(它|他|她|这个|那个|上述|该|此)", text)


def _bigrams(s: str) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else ({s} if s else set())


def _near_duplicate(a: str, b: str, threshold: float = 0.8) -> bool:
    """字符 bigram Jaccard。中文没空格，不依赖分词器。"""
    x, y = _bigrams(a), _bigrams(b)
    if not x or not y:
        return False
    return len(x & y) / len(x | y) >= threshold


# 归一化时剔除的字符：空白 + 中英文标点。全角/半角、有无空格都不该影响
# "这句话是不是原文里的" 这个判断。
_NORM_RE = re.compile(r"[\s，。；：、！？·…—–\-（）()\[\]【】《》“”\"'']+")


def _normalize(s: str) -> str:
    return _NORM_RE.sub("", s or "")


def _containment(needle: str, hay: str) -> float:
    """needle 的 bigram 有多大比例出现在 hay 里（包含度，不是 Jaccard）。

    用包含度而非 Jaccard：这里 hay 是整段材料，比 needle 长得多，
    Jaccard 会因为 hay 里的大量无关 bigram 而被稀释到极低。
    """
    a, b = _bigrams(needle), _bigrams(hay)
    return len(a & b) / len(a) if a else 0.0


def _grounded(quote: str, cleaned: str) -> bool:
    """quote 能否在原文里找到依据（防编造闸）。三级判定，从严到宽：

    1. 精确子串
    2. 归一化（去空白与标点）后子串
    3. bigram 包含度 >= 0.9

    为什么不能只用第 1 级：实测中文里"适应黑暗约 20 分钟"（有空格）与模型写的
    "约20分钟"会让精确子串失败，导致**几乎所有好条目被误判为编造**——2026-09-11
    的度量里因此只剩 1-3 条入账，知识大量丢失。第 3 级的 0.9 阈值仍能拦住编造：
    凭空生成的句子与该段材料的 bigram 重合度远低于 0.9。
    """
    if not quote:
        return False
    if quote in cleaned:
        return True
    q, c = _normalize(quote), _normalize(cleaned)
    if q and q in c:
        return True
    return _containment(q or quote, c or cleaned) >= 0.9


def _quality_filter(items: list[dict], cleaned: str) -> list[dict]:
    """确定性质量过滤。最关键的一条：quote 必须是原文子串，否则判为编造。"""
    out: list[dict] = []
    for it in items:
        text = str(it.get("text", "")).strip()
        quote = str(it.get("quote", "")).strip()
        if not text:
            continue
        if not _looks_durable(text):
            continue
        # 防编造：模型必须给出材料中真实存在的支撑句
        if not _grounded(quote, cleaned):
            logger.info("[extraction] 丢弃无原文支撑的条目: %s | quote=%s",
                        text[:40], quote[:40])
            continue
        if any(_near_duplicate(text, kept["text"]) for kept in out):
            continue
        out.append({"text": text, "kind": str(it.get("kind", "knowledge")), "quote": quote})
        if len(out) >= MAX_ITEMS:
            break
    return out


def _llm_extract(cleaned: str) -> list[dict]:
    """一次保守 LLM 调用。失败返回 []，由调用方决定是否走规则兜底。"""
    from langchain_deepseek import ChatDeepSeek
    import httpx

    # 提取要确定性，temperature 压到 0（_build_llm 是 0.3，是给创作类节点用的）
    llm = ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0.0,
        http_client=httpx.Client(trust_env=False),
    )
    resp = llm.invoke(_EXTRACT_PROMPT.format(max_items=MAX_ITEMS, content=cleaned[:6000]))
    text = (resp.content or "").strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    data = json.loads(text.strip())
    items = data.get("items", []) if isinstance(data, dict) else []
    return items if isinstance(items, list) else []


def _rule_based_fallback(cleaned: str) -> list[dict]:
    """LLM 不可用时的兜底：取通过过滤的首句。只由原文拼装，不可能编造。"""
    out: list[dict] = []
    for sent in re.split(r"[。！？\n]", cleaned):
        s = sent.strip()
        if _looks_durable(s):
            out.append({"text": s, "kind": "knowledge", "quote": s})
            if len(out) >= _RULE_MAX:
                break
    return out


def extract_memories(content: str, topic: str = "") -> list[dict]:
    """从一段回答里提炼可长期保留的条目。

    返回 [{"text", "kind", "quote"}]，可能为空——**空是正常结果**，表示这段内容
    没有值得长期记住的东西（闲聊、纯时效的观测计划等）。调用方据此决定不写入。

    任何异常都不抛出：提炼失败退化为规则兜底，再失败就返回空。
    """
    if not content or not content.strip():
        return []

    cleaned = _prefilter(content)
    if len(cleaned) < MIN_KEEP_CHARS:
        logger.info("[extraction] 过滤后仅 %d 字（主题 %s），判定无可沉淀内容",
                    len(cleaned), topic or "?")
        return []

    try:
        items = _quality_filter(_llm_extract(cleaned), cleaned)
        if items:
            logger.info("[extraction] LLM 提炼 %d 条（主题 %s）", len(items), topic or "?")
            return items
        logger.info("[extraction] LLM 返回空，转规则兜底（主题 %s）", topic or "?")
    except Exception as exc:
        logger.warning("[extraction] LLM 提炼失败，转规则兜底: %s", exc)

    return _rule_based_fallback(cleaned)
