"""生产与评测共用的文本小工具（JSON 提取、bigram 相似度、记忆过滤、来源抽取）。"""

import json
import re

_URL_RE = re.compile(r"https?://[^\s)\]>，。；、\"']+")
_SOURCE_HEAD_RE = re.compile(r"^\s*#{1,6}\s*📚?\s*来源")

_NARRATION_RE = re.compile(
    r"我来|让我|正在|已搜索|根据搜索结果|调用工具|下一步|获取到|抓取|打开网页|搜索一下|我来查"
)
_EPHEMERAL_RE = re.compile(
    r"今晚|今夜|明晚|今晨|本周|本月|今日|当天|当日"
    r"|\d{1,2}\s*[:：]\s*\d{2}"
    r"|照明度|月相|月照|满月|高度角|方位角|视直径|中天时间|最佳观赏时间"
)
_SCAFFOLD_RE = re.compile(r"^\s*(#{1,6}\s|>\s|\||```|~~~|---\s*$|\*\*\*\s*$)")

BULLET_RE = re.compile(r"^\s*[-*+•]\s*|^\s*\d+[.、)]\s*")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；!?;])")

MIN_KEEP_CHARS = 5


def prefilter_for_memory(content: str) -> tuple[str, int]:
    """删掉含时间词或工具叙述的句子，返回 (剩余正文, 删掉几句)。"""
    kept: list[str] = []
    dropped = 0
    for raw in content.splitlines():
        line = raw.strip()
        if not line or _SCAFFOLD_RE.match(line):
            continue
        for sent in _SENT_SPLIT_RE.split(BULLET_RE.sub("", line)):
            s = sent.strip()
            if not s:
                continue
            if _NARRATION_RE.search(s) or _EPHEMERAL_RE.search(s):
                dropped += 1
                continue
            kept.append(s)
    if not dropped:
        return content, 0
    return "\n".join(kept).strip(), dropped


def harvest_sources(content: str) -> list[str]:
    """从「## 📚 来源」小节抓 URL（没有该小节时退化为全文抓），最多 10 条。"""
    lines = content.splitlines()
    start = next((i for i, l in enumerate(lines) if _SOURCE_HEAD_RE.match(l)), None)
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
    """从模型输出里提取 JSON 对象（容忍围栏、尾部杂文、字符串内换行）；失败返回 None。"""
    if not text:
        return None
    text = text.strip().replace("```json", "```")
    if text.startswith("```") and "```" in text[3:]:
        text = text.split("```", 2)[1].strip()
    try:
        return json.loads(text, strict=False)
    except (json.JSONDecodeError, ValueError):
        pass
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
    """needle 的 bigram 有多大比例出现在 hay 里（包含度，不是 Jaccard）。"""
    a, b = bigrams(needle), bigrams(hay)
    return len(a & b) / len(a) if a else 0.0
