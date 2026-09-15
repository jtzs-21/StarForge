"""生产与评测**共用**的文本小工具。

**为什么单独成一个模块**：下面这几段逻辑同时被「生产侧」（`starforge.orchestration.multiagent`
各决策节点、`starforge.sources.memory` 写记忆）与「评测侧」（`starforge.eval.*` 打分）
依赖。放在任意一侧都逼对方跨层 import；而两边各写一份（2026-09-12 盘点时的实况：
`extract_json` 有 3 处、字符 bigram 有 2 对）会**静默分叉** ——
最要命的一处是评分器与被测对象用的不是同一套相似度，
指标就不再测它声称测的东西，而且**不会红**。

`harvest_sources` 是 2026-09-12 从 `starforge.extraction` 搬进来的：那个模块
（自建提炼）已随换回 mem0 一并删除，但来源抽取与提炼无关，两处消费方
（`multiagent._write_items` 写主题来源、`eval/judge.py` 判回答有无出处）都还在。
"""

import json
import re

# 从「## 📚 来源」小节抓 URL。`_SOURCE_HEAD_RE` 认那段小节的标题行。
_URL_RE = re.compile(r"https?://[^\s)\]>，。；、\"']+")
_SOURCE_HEAD_RE = re.compile(r"^\s*#{1,6}\s*📚?\s*来源")


def harvest_sources(content: str) -> list[str]:
    """从「## 📚 来源」小节抓 URL。没有该小节时退化为全文抓。

    确定性、无 LLM。修的是"metadata.sources 永远是 []"——实测 142 条记忆里 130 条
    的 sources 为空，因为 memory_save 工具从不传这个参数。

    注意它抓的是**整段回答**的 URL 列表：回答里绝大多数行标的都是「搜索结果」
    「APOD」这种名字，事实→URL 的对应关系本来就不可还原。所以来源是**主题级**的
    （存在 SQLite `topic_sources` 表），不是每条记忆各挂一份——历史上逐条挂，
    实测 81.6% 的挂载是重复的。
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


def extract_json(text: str) -> dict | None:
    """从模型输出里提取 JSON 对象。处理 markdown 围栏、尾部杂文、字符串内字面换行。

    推理模型常输出"长思考 + 末尾一段 JSON"，且 reason 理由里可能用真实换行而非 \\n
    转义、JSON 后面还可能跟"谢谢"之类的杂文。这三种情况都会让朴素实现
    （整串解析 + 从末尾 { 盲目截到文本尾）失败。修复：
    1) json.loads(strict=False) 容忍字符串内的字面换行/制表符（LLM 高频犯错点）；
    2) 不再截到文本末尾，而是括号配对出完整的 {...} 块逐个解析（按出现顺序，
       通常是外层正式 JSON），既容忍 JSON 后跟杂文，也避免 reason 里的孤立 {
       被截取成残缺片段。

    解析不出来返回 None —— **调用方必须处理**，别直接下标取值。
    """
    if not text:
        return None
    text = text.strip().replace("```json", "```")
    if text.startswith("```") and "```" in text[3:]:
        text = text.split("```", 2)[1].strip()
    # 正序整串直接解析（content 就是干净 JSON 的最常见情形）
    try:
        return json.loads(text, strict=False)
    except (json.JSONDecodeError, ValueError):
        pass
    # 括号配对：跳过字符串内的 {}，收集每个深度归零的完整 {...} 块，逐个尝试
    blocks: list[str] = []
    start, depth = -1, 0
    in_str, esc = False, False
    for j, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = j
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                blocks.append(text[start:j + 1])
    for block in blocks:
        try:
            return json.loads(block, strict=False)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def bigrams(s: str) -> set[str]:
    """字符 bigram 集合。中文没空格，用字符级 n-gram 做相似度——不需要 jieba。"""
    s = re.sub(r"\s+", "", s)
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def bigram_overlap(needle: str, hay: str) -> float:
    """needle 的 bigram 有多大比例出现在 hay 里（包含度，不是 Jaccard）。

    用包含度而非 Jaccard：hay 通常比 needle 长得多，
    Jaccard 会被 hay 里的大量无关 bigram 稀释到极低。
    """
    a, b = bigrams(needle), bigrams(hay)
    return len(a & b) / len(a) if a else 0.0
