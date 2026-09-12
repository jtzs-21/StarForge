"""引用核对：把回答里引用的 URL 对回**本轮真正检索到的** URL。

**为什么需要——这是证据门控剩下的那个洞。**

`evidence.assess()` 原先只判断"有没有成功调过工具"和"回答里有没有 URL"。
可模型完全可以**列出它自己编的 URL**：门控看见"有 URL、工具也调过"，放行。
搜索全挂 + 编造来源这种情形拦得住（失败的工具不算证据），
但"搜到了 A、却在报告里写 B"拦不住。

**做法来自两个独立参考实现**（本轮调研）：
- deer-flow 的 `receipt_verification.py`：纯函数、无 IO、无 LLM，把子 agent 报告里的
  引用逐条对回它自己的**工具执行流水**，区分 unknown / failed / anchor mismatch。
- langchain-ai/open_deep_research 的评测脚本：把报告里的 URL 集合与"实际抓到的材料"
  里的 URL 集合**做差集**，凭空出现的 URL 即为幻觉引用。
两者指向同一件事：**引用必须在"检索到的东西"里有出处。**

**措辞纪律**（照抄 deer-flow）：布尔量叫 `resolved` / `unverified`，
**不用 `verified` / `passed` 这类强肯定词** —— 强肯定词要留给真正的硬门，
否则模型与用户会把"能对上出处"读成"内容正确"。能对上出处 ≠ 内容为真。

本模块**不调用 LLM、不触网、不读库**，因此可以完全离线单测（这也是它的价值：
判定必须可复现，不能每次不一样）。
"""

import logging
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

logger = logging.getLogger(__name__)

# URL 提取。**必须把 CJK 字符整个排除在 URL 之外**：中文行文里
# "见 https://a.com/x 和 https://b.com/y，还有…" 是常态，若只排除部分中文标点，
# 正则会把 "，还有…" 一起吞进 URL，于是"引用的 URL"永远对不上"检索到的 URL"。
_URL_RE = re.compile(
    r"https?://[^\s<>\"'"
    r"一-鿿"      # CJK 统一汉字
    r"　-〿"      # CJK 标点（。、，等）
    r"＀-￯"      # 全角字符（（）：；等）
    r"]+",
    re.I,
)
# 归一化时要剥掉的尾部标点：即使正则已排除 CJK，ASCII 标点仍会粘上（英文行文 "see https://a.com."）
_TRAILING = ".,;:!?)]}>，。；：！？）】》、"

# 归一化时丢掉的跟踪参数（同一篇文章带不带 utm_* 是同一个来源）
_TRACKING_PREFIXES = ("utm_", "ref_", "fbclid", "gclid", "spm", "from")

# 回答里声称"以下是来源"的小节标题。用于判断回答是否在**主张**自己有外部依据。
_SOURCE_HEAD_RE = re.compile(r"^#{1,4}\s*.*(来源|参考资料|references|sources)", re.I | re.M)

# 本模块判定的边界，必须跟着结论一起给出去。
_LIMITATION = "只核对出处是否存在，不校验内容是否正确"


def normalize_url(url: str) -> str:
    """把 URL 归一到可比较的形式。

    只做**不会改变指向**的归一化；宁可放过（少判几条"编造"），
    也不要因为 `www.` 有无、尾斜杠、`utm_*` 这类差异误报 ——
    误报的代价是拦下一条本来正确的回答。
    """
    url = (url or "").strip().rstrip(_TRAILING)
    try:
        parts = urlsplit(url)
    except ValueError:
        return url.lower()
    if not parts.netloc:
        return url.lower()
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    # 丢掉跟踪参数，保留其余查询参数（它们可能影响内容）
    query = urlencode([
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith(_TRACKING_PREFIXES)
    ])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), host, path, query, ""))   # fragment 丢弃


def extract_urls(text: str) -> list[str]:
    """从任意文本里抽 URL（去重、保序、已归一化）。"""
    seen, out = set(), []
    for raw in _URL_RE.findall(text or ""):
        u = normalize_url(raw)
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def has_source_section(answer: str) -> bool:
    """回答是否有一节声称"来源/参考资料"。"""
    return bool(_SOURCE_HEAD_RE.search(answer or ""))


@dataclass(frozen=True)
class CitationVerdict:
    """引用核对结果。

    字段名刻意用 `resolved` / `unverified` 而不是 verified/passed —— 见模块 docstring。
    """
    cited: tuple[str, ...] = ()        # 回答里引用到的 URL（归一化后）
    resolved: tuple[str, ...] = ()     # 能在本轮检索结果里对上出处的
    unverified: tuple[str, ...] = ()   # 对不上出处的（可能是编的，也可能是既有知识）
    has_sources: bool = False          # 回答是否主张自己有来源
    retrieved_count: int = 0           # 本轮检索到的 URL 总数（用于判断"检索过没有"）

    @property
    def fabricated_claim(self) -> bool:
        """回答**主张有来源**、却引用了对不上出处的 URL。

        只在"主张有来源"时才判定：没有来源小节时，正文里出现一个 URL
        （比如提到 `https://apod.nasa.gov` 这个站点）不该被当成编造来源。
        """
        return self.has_sources and bool(self.unverified)

    def summary(self) -> str:
        """给用户/模型看的一句话。始终带上边界说明。"""
        if not self.cited:
            return f"引用核对：未引用任何 URL（{_LIMITATION}）"
        return (f"引用核对：引用 {len(self.cited)} 条，对上出处 {len(self.resolved)} 条，"
                f"对不上 {len(self.unverified)} 条（{_LIMITATION}）")


def verify(answer: str, retrieved: list[str]) -> CitationVerdict:
    """核对回答里的引用。

    retrieved 传**本轮检索到的所有 URL**（成功工具输出里抽出来的）。
    """
    cited = extract_urls(answer)
    # 检索池**也要归一化**：否则答案里写 https://nasa.gov/x 而检索到的是
    # https://www.nasa.gov/x?utm_source=… 就永远对不上，把正确引用判成编造。
    pool = {normalize_url(u) for u in (retrieved or []) if u}
    resolved = [u for u in cited if u in pool]
    unverified = [u for u in cited if u not in pool]
    verdict = CitationVerdict(
        cited=tuple(cited), resolved=tuple(resolved), unverified=tuple(unverified),
        has_sources=has_source_section(answer), retrieved_count=len(pool),
    )
    if verdict.unverified:
        logger.info("[citations] 对不上出处的引用 %d 条：%s",
                    len(unverified), "、".join(unverified[:3]))
    return verdict
