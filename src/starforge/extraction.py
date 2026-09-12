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

# 单条上限。**与 eval/datasets/memquality/*.yaml 的 max_items 必须同值** ——
# 评分项 cap_ok 比的是 `len(stored) <= fixture.max_items`，两边错位会让四个 fixture
# 无条件各扣 0.10（实测改动前 n_stored 恒等于 5，说明提取一直在顶格）。
MAX_ITEMS = 8          # 单次沉淀的硬上限（宁少勿多）
MIN_TEXT_CHARS = 8     # 短于此不值得独立成条
MAX_TEXT_CHARS = 200   # 长于此说明没提炼，是在抄
# 兜底路径**单独**的长度上限。不能复用 MAX_TEXT_CHARS：_looks_durable 是过滤层与
# 兜底共用的，改一个会同时放宽另一个 —— 而 compression_ok 存在的唯一理由就是抓
# "兜底存原文"这条降级路径，等于把唯一的探测器关掉。
_RULE_MAX_CHARS = 200
# 总量预算系数：沉淀下来的总字数不得超过原文的这个比例。
# 与 memquality 的 compression_ok（`sum(len) <= 0.6 * len(input)`）同一个口径 ——
# 区别是那条是**度量**，这条是**代码保证**：靠提示词自律会失手，靠闸门不会。
_COMPRESSION_RATIO = 0.6
MIN_KEEP_CHARS = 80    # 过滤后剩余不足此长度 → 判定"没有可沉淀的内容"
_RULE_MAX = 2          # 规则兜底最多存几条

# 保守提炼提示词。与 Giftia 的关键一致处：**允许返回空**、禁止推测、硬上限。
#
# 第 4–5、7 条改自 mem0 的 ADDITIVE_EXTRACTION_PROMPT
# （.venv/Lib/site-packages/mem0/configs/prompts.py:468-944）里
# "**一条记忆怎么写**"那一节。它是给个人助理写的（抽用户偏好/计划/关系），
# "抽什么"不能照搬，但这几条对天文事实同样成立：
#   · Contextually Rich, Not Atomic —— 事实连同周边语境，不打散成碎片
#   · Concise but Complete（15-80 words）—— 1–2 句；专名/数量/枚举多时最多 3 句
#   · When a topic has too many details, SPLIT into multiple focused memories
#     rather than compressing details away —— **细节多就拆条，不是压掉**
#   · Preserve Specific Details — Never Generalize —— 专名/编号/数值是最高价值的信息
#
# 第 6 条**不在 mem0 里**，是我们补的：`_grounded` 那道防编造闸只验证 quote 在原文里
# 存在，**验证不了这句话说的是"是"还是"不是"** —— "暗粒子成分仍是未解之谜"被抽成
# "暗斑由 X 构成"，quote 照样对得上。度量在极性这一维上是盲的，只能靠提示词加硬规则。
_EXTRACT_PROMPT = """你是记忆提炼器。从下面的中文材料中提炼值得长期记住的条目。

规则：
1. 只提取材料中【明确写出】的事实，不得推测、外推或补全
2. 必须丢弃：时效数据（日期、某天几点、今晚可见、月相、照明度、观测角度）、
   工具执行叙述（"我来搜索/正在联网/根据搜索结果"）、寒暄、与主题无关的旁支
3. 保留：概念定义、机制原理、稳定的物理量与史实、人物生平与成就、历史结论、
   用户主动透露的长期偏好
4. 每条 1–2 句，自洽、脱离上下文也能读懂（不得出现"如上所述/这个/它"等指代）；
   含多个专有名词、具体数量或成串枚举时，最多可写到 3 句。
   **细节太多时拆成多条，不要把细节压掉。**
5. **绝不泛化**：专有名词、编号、数值、年份、量词一律原样保留 ——
   写"跨度约 13000×6600 公里"不写"尺度很大"；写"发现于 1752 年"不写"十八世纪中叶"；
   写"风速约 432 km/h"不写"风速极快"。数值要精确，不四舍五入、不模糊化。
6. **保留原文的确定性程度**：材料说"未解之谜 / 尚未证实 / 推测 / 可能 / 据估计"的，
   必须原样保留这个限定词，**禁止把推测写成结论、把未知写成已知**。
7. 抽的是**内容本身**，不是"用户做了什么"：写"大红斑是反气旋风暴"，
   不写"材料介绍了大红斑"；写黑洞的物理结论，不写"用户整理了一份黑洞报告"。
8. **条目里不要写来源、出处、"据…报道"** —— 出处是主题级的元信息，正文再写一遍是重复。
9. 最多 {max_items} 条，宁少勿多；若没有值得长期记住的内容，返回空数组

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


def _apply_budget(out: list[dict], source_chars: int) -> list[dict]:
    """总量闸：沉淀下来的总字数不得超过**原始材料**的 `_COMPRESSION_RATIO`。

    **为什么要在代码里拦**：这是 `memquality.compression_ok` 度量的同一个口径，
    但度量只能"发现超了"，代码才能"保证不超"。而超了是**真损失**——
    `person-carl-sagan` 那条 fixture 的预算是 480 字，实测有一次恰好 481，
    超 1 个字符就整项归零。把总长交给提示词自律，等于把这项交给运气。

    **分母必须是原始材料长度，不能是 `_prefilter` 之后的 `cleaned`**：
    度量比的是 `0.6 * len(fixture.input)`，而 `cleaned` 永远比它短
    （prefilter 会丢掉时效行、叙述行、Markdown 脚手架）。用 cleaned 会让闸门
    比判据更紧，把合法条目也裁掉 —— 实测踩过：三个单测里 `cleaned` 都只有百来字，
    预算被压到 101 字，一条正当的事实都留不下。

    超预算时从**尾部**逐条丢（模型被要求按重要性排序，越靠后越次要），
    而不是整体失败 —— 丢掉最弱的一条仍比一条都不留好。
    """
    budget = int(_COMPRESSION_RATIO * source_chars)
    while out and sum(len(it["text"]) for it in out) > budget:
        dropped = out.pop()
        logger.info("[extraction] 总量超预算（%d 字 > %d），丢弃末条: %s",
                    sum(len(it["text"]) for it in out) + len(dropped["text"]),
                    budget, dropped["text"][:30])
    return out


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
    """LLM 不可用时的兜底：取通过过滤的首句。只由原文拼装，不可能编造。

    **长度上限用自己的 `_RULE_MAX_CHARS`，不复用 `MAX_TEXT_CHARS`**：
    `_looks_durable` 是这里与 `_quality_filter` 共用的，复用一个上限会让两边一起松。
    而 `compression_ok` 存在的**唯一理由**就是抓这条降级路径（见 memquality.py:39），
    把它放宽等于自己把探测器关掉。

    切句方式与长度上限都**刻意没动**（仍是按 `。！？\n` 取首句）：
    上限只加了一道 `_RULE_MAX_CHARS`，改动越小越好验证。
    """
    out: list[dict] = []
    for sent in re.split(r"[。！？\n]", cleaned):
        s = sent.strip()
        if len(s) > _RULE_MAX_CHARS:
            continue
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

    # 总量闸只在这一层做：**只有这里拿得到原始 `content`**，而闸门的分母
    # 必须是原始材料长度（与 memquality 的 compression_ok 同口径）。
    # 放进 _quality_filter 的话它只有 `cleaned`，闸门会比判据更紧。
    try:
        items = _quality_filter(_llm_extract(cleaned), cleaned)
        if items:
            kept = _apply_budget(items, len(content))
            logger.info("[extraction] LLM 提炼 %d 条（主题 %s）", len(kept), topic or "?")
            return kept
        logger.info("[extraction] LLM 返回空，转规则兜底（主题 %s）", topic or "?")
    except Exception as exc:
        logger.warning("[extraction] LLM 提炼失败，转规则兜底: %s", exc)

    return _apply_budget(_rule_based_fallback(cleaned), len(content))
