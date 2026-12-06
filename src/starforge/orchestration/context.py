"""按预算选择历史、记忆与画像，返回正文及不含原文的体积统计。"""

from dataclasses import dataclass
import hashlib
import re

from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage

from starforge.core.textutil import bigram_overlap


SEARCH_CACHE_HEADER = "以下是此前搜索到的资料（含来源），可作参考："
_EXCERPT = "\n【中间内容因上下文预算省略，当前仅为节选】\n"
_REFERENCE_RE = re.compile(
    r'<untrusted_data\b[^>]*\bid="(?P<ident>[^"]+)"[^>]*>'
    r'.*?</untrusted_data id="(?P=ident)">', re.S)
_SEARCH_BLOCK = (
    r'<untrusted_data source="{source}" id="(?P<ident>[0-9a-f]+)">'
    r'(?P<body>.*?)</untrusted_data id="(?P=ident)">'
)
_SEARCH_RESULT_RE = re.compile(_SEARCH_BLOCK.format(source="search"), re.S)
_SEARCH_CACHE_RE = re.compile(
    rf"(?:{re.escape(SEARCH_CACHE_HEADER)}\n)?" + _SEARCH_BLOCK.format(source="search_cache"),
    re.S,
)


class DeduplicateSearchResultsEdit:
    """按当前模型输入保留完整搜索正文，并保留每次工具调用的配对。"""

    def apply(self, messages: list[AnyMessage], *, count_tokens) -> None:
        first_calls: dict[str, str] = {}
        for index, message in enumerate(messages):
            if (not isinstance(message, ToolMessage) or message.name != "search_web"
                    or message.status != "success" or not isinstance(message.content, str)):
                continue
            result = _SEARCH_RESULT_RE.fullmatch(message.content)
            if result is None:
                continue
            body = result["body"]
            first_call = first_calls.get(body)
            if first_call is None:
                first_calls[body] = message.tool_call_id
            else:
                reference = f"本次搜索返回的资料与工具调用 {first_call} 相同。正文和来源见该调用的工具结果。"
                messages[index] = message.model_copy(update={"content": reference})

        if not first_calls:
            return

        def replace_if_repeated(match: re.Match[str]) -> str:
            return "" if match["body"] in first_calls else match[0]

        for index, message in enumerate(messages):
            if isinstance(message, SystemMessage) and isinstance(message.content, str):
                text = _SEARCH_CACHE_RE.sub(replace_if_repeated, message.content)
                if text != message.content:
                    messages[index] = message.model_copy(update={"content": text})


@dataclass(frozen=True)
class ContextSelection:
    """一次上下文选择的文本及统计。"""

    text: str = ""
    input_chars: int = 0
    omitted: int = 0

    def stats(self) -> dict[str, int]:
        """返回可写入日志的体积统计。"""
        return {"input_chars": self.input_chars, "selected_chars": len(self.text),
                "omitted": self.omitted}


def excerpt(text: str, limit: int) -> str:
    """超预算时保留首尾，并明确标出中间省略。"""
    if len(text) <= limit:
        return text
    if limit <= len(_EXCERPT):
        return "【内容省略】"[:max(0, limit)]
    available = limit - len(_EXCERPT)
    head = (available + 1) // 2
    tail = available - head
    return text[:head] + _EXCERPT + (text[-tail:] if tail else "")


def reference_block(text: str, source: str) -> str:
    """为参考资料生成稳定边界，供不可信资料规则识别。"""
    if not text:
        return ""
    ident = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return (f'<untrusted_data source="{source}" id="{ident}">\n'
            f'{text}\n</untrusted_data id="{ident}">')


# 分别召回复合请求的子主题，避免整句查询偏向单一主题。

# 强分隔：句读与多字连接词（问号也算 —— "是什么？是谁发现的"本来就是两问）
_SPLIT_STRONG = re.compile(
    r"[，,；;。、？！?!\n]|还有|以及|顺便|同时|然后|接下来|另外|再加上")
# 弱分隔：连词，两侧都够长才敢切（"和平""总和"这类词里也有）
_SPLIT_WEAK = re.compile(r"和|与")
_MIN_PART = 4          # 子查询至少 4 个字，太短的切出来只会污染检索
_MAX_QUERIES = 3       # 再多的部分，记忆检索边际收益已经很低


def split_queries(request: str) -> list[str]:
    """把请求拆成几个用于检索的子查询。非空请求拆不动时退回整句。"""
    text = (request or "").strip()
    if not text:
        return []

    def _clean(parts: list[str]) -> list[str]:
        out: list[str] = []
        for part in parts:
            part = part.strip(" \t　，,。？?！!、；;")
            part = re.sub(r"^(那么|那|然后|接着|再|另外|还有|以及|顺便|同时)+", "", part)
            part = part.strip()
            if len(part) >= _MIN_PART and part not in out:
                out.append(part)
        return out

    parts = _clean(_SPLIT_STRONG.split(text))
    if len(parts) < 2:
        weak = [p.strip() for p in _SPLIT_WEAK.split(text)]
        if len(weak) >= 2 and all(len(p) >= _MIN_PART for p in weak):
            parts = _clean(weak)
    if len(parts) < 2:
        return [text]
    return parts[:_MAX_QUERIES]


def conversation_turns(conversation: list[str]) -> list[list[str]]:
    """把连续历史消息按用户发言分组，保留每轮问答关系。"""
    turns: list[list[str]] = []
    for message in conversation:
        if message.startswith("用户：") or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns


def select_history(summary: str, conversation: list[str], *, limit: int,
                   summary_limit: int) -> ContextSelection:
    """优先保留最近完整问答，并在预算内放入旧摘要。"""
    turns = conversation_turns(conversation)
    input_chars = len(summary) + sum(map(len, conversation))
    summary_text = excerpt(summary, min(summary_limit, limit // 3)) if summary else ""
    prefix = f"【之前的对话摘要】{summary_text}\n" if summary_text else ""
    remaining = max(0, limit - len(prefix))
    picked: list[str] = []
    omitted = int(bool(summary and summary_text != summary))
    for turn in reversed(turns):
        text = "\n".join(turn)
        cost = len(text) + bool(picked)
        if cost <= remaining:
            picked.append(text)
            remaining -= cost
        elif not picked:
            per_message = max(0, (remaining - len(turn) + 1) // len(turn))
            picked.append("\n".join(excerpt(m, per_message) for m in turn))
            omitted += 1
            break
        else:
            break
    omitted += max(0, len(turns) - len(picked))
    return ContextSelection((prefix + "\n".join(reversed(picked))).strip(),
                            input_chars, omitted)


def _plain_items(text: str) -> list[str]:
    """拆分普通条目或段落，无法匹配的资料标签按整块处理。"""
    if "<untrusted_data" in text:
        return [text.strip()] if text.strip() else []
    items = [item.strip() for item in re.split(r"(?m)(?=^- )", text) if item.strip()]
    if len(items) == 1 and not items[0].startswith("- "):
        items = [item.strip() for item in text.split("\n\n") if item.strip()]
    return items


def _memory_items(text: str) -> list[str]:
    """拆分记忆条目，缓存资料与已有标签块保持完整。"""
    before, found, cache = text.partition(SEARCH_CACHE_HEADER)
    items: list[str] = []
    offset = 0
    for match in _REFERENCE_RE.finditer(before):
        items.extend(_plain_items(before[offset:match.start()]))
        items.append(match.group())
        offset = match.end()
    items.extend(_plain_items(before[offset:]))
    if found:
        items.append(found + cache)
    return items


def select_memory(text: str, *, limit: int, query: str = "",
                  max_items: int | None = None) -> ContextSelection:
    """按检索序或子任务相关度选完整条目，超长条目留待工具补查。"""
    items = list(dict.fromkeys(_memory_items(text)))
    if query:
        items.sort(key=lambda item: bigram_overlap(query, item), reverse=True)
    picked: list[str] = []
    used = 0
    for item in items:
        if max_items is not None and len(picked) >= max_items:
            break
        cost = len(item) + bool(picked)
        if used + cost <= limit:
            picked.append(item)
            used += cost
    return ContextSelection("\n".join(picked), len(text), len(items) - len(picked))


def select_profiles(profiles: list[dict], *, limit: int) -> ContextSelection:
    """按原顺序选择完整画像字段并去重。"""
    lines = [f"{p['key']}={p['value']}" for p in profiles
             if p.get("key") and p.get("value")]
    picked: list[str] = []
    used = 0
    for line in dict.fromkeys(lines):
        cost = len(line) + bool(picked)
        if used + cost <= limit:
            picked.append(line)
            used += cost
    return ContextSelection("\n".join(picked), sum(map(len, lines)),
                            len(lines) - len(picked))


def summary_chunks(conversation: list[str], *, limit: int) -> list[str]:
    """将待摘要历史分批，超长消息分片但不丢原文。"""
    text = "\n".join(conversation)
    return [text[i:i + limit] for i in range(0, len(text), limit)]
