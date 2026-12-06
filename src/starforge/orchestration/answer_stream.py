"""将一轮图事件和已确认的结果转换为 SSE 帧。"""

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterable, AsyncIterator, Collection

from starforge.middleware.logger import display_thread
from starforge.orchestration.context import split_queries
from starforge.tools.contract import is_failure

# 保留流式日志原有的 JSONL logger 筛选维度。
logger = logging.getLogger("starforge.orchestration.multiagent")

_DELTA_CHUNK = 120
_FALLBACK_CHUNK = 240
# 太短又不像开头，多半是「好的」这类衬词。
_LEAD_HOLD_CHARS = 20
_BODY_MARKS = ("#", ">", "-", "*", "|", "**", "【", "「", "1.", "2.")

_TOOL_STATUS = {
    "search_web": "正在联网搜索…",
    "fetch_web_page": "正在读取网页/PDF 原文…",
    "observe_sky": "正在计算天象…",
    "nasa_apod": "正在获取今日天文图…",
    "nasa_neo": "正在查询近地小行星…",
    "get_date_info": "正在查询今日历法…",
}

_TOOL_LABEL = {
    "search_web": "联网搜索",
    "fetch_web_page": "读取网页",
    "observe_sky": "天象计算",
    "nasa_apod": "NASA 每日天文图",
    "nasa_neo": "NASA 近地天体",
    "get_date_info": "查询今日历法",
}


def review_suffix(comment: str, passed: bool) -> str:
    """评审建议的展示后缀，空字符串表示不附加。"""
    comment = (comment or "").strip()
    if passed or not comment:
        return ""
    return "\n\n---\n\n**评审建议**：" + comment.strip()


def format_review(answer: str, comment: str, passed: bool = False) -> str:
    """把评审建议附到回答末尾。"""
    return answer + review_suffix(comment, passed)


def _owner_of(path, meta: dict | None = None) -> str:
    """这条流式消息出自哪个 agent（`supervisor` / 某个 worker / `compose` …）。"""
    name = (meta or {}).get("lc_agent_name")
    if name:
        return str(name)
    segs = [str(p).split(":", 1)[0] for p in path]
    return segs[1] if len(segs) > 1 else (segs[0] if segs else "")


def _worker_call_names(msg) -> set[str]:
    """交接参数收齐前，工具名可能只出现在分片里。"""
    names: set[str] = set()
    for calls in (getattr(msg, "tool_calls", None), getattr(msg, "tool_call_chunks", None)):
        for call in calls or []:
            name = str((call or {}).get("name") or "")
            if name.startswith("transfer_to_"):
                names.add(name)
    return names


def _text_of(msg) -> str:
    """这条消息的正文。走 `content_blocks`，换 provider 也不用改这里。"""
    blocks = getattr(msg, "content_blocks", None)
    if blocks:
        parts = [b.get("text") or "" for b in blocks if b.get("type") == "text"]
        if parts:
            return "".join(parts)
    content = getattr(msg, "content", "")
    return content if isinstance(content, str) else ""


def _reasoning_of(msg) -> str:
    blocks = getattr(msg, "content_blocks", None) or []
    return "".join(b.get("reasoning") or "" for b in blocks if b.get("type") == "reasoning")


def _is_process_text(text: str) -> bool:
    """判断是否为研究员工具循环中的过程性文字（非最终报告）。"""
    stripped = text.strip()
    return len(stripped) <= 60 and stripped.startswith(
        ("我来", "让我", "现在", "我将", "正在", "根据这", "让我继续"),
    )


async def _chunked(text: str, size: int = _DELTA_CHUNK):
    """限制每帧正文的大小，并在帧间让出事件循环。"""
    for start in range(0, len(text), size):
        yield {"delta": text[start:start + size]}
        await asyncio.sleep(0)


def _tool_summary(name: str, content: str, ok: bool) -> str:
    """把工具结果压成一行人话。"""
    if not ok:
        return "失败"
    text = re.sub(r"</?untrusted_data[^>]*>", "", content or "")
    if name == "search_web":
        n = sum(1 for line in text.splitlines() if line.startswith("- "))
        return f"找到 {n} 条资料" if n else "无结果"
    return "完成"


class _AnswerProjection:
    """保存单轮投影所需的计时、交接和正文缓冲。"""

    def __init__(self, request: str, request_id: str, thread_id: str, started_at: float,
                 worker_names: Collection[str], worker_tool_names: Collection[str]):
        self.request = request
        self.request_id = request_id
        self.thread_id = thread_id
        self.started_at = started_at
        self.worker_names = worker_names
        self.worker_tool_names = worker_tool_names

        self.ttft_ms: float | None = None
        self.lead_checked: set[str] = set()
        self.held_leads: dict[str, str] = {}
        self.model_started: dict[str, float] = {}
        self.tools_started: dict[str, float] = {}
        self.tool_spans: dict[str, int] = {}

        self.parts_announced = False
        self.multiple_parts = False
        self.handoffs_seen: set[str] = set()
        self.dispatch_rounds = 0
        self.dispatch_counted = False

    def initial_frames(self):
        yield {"status": "正在分析你的问题…"}
        if len(split_queries(self.request)) > 1:
            self.parts_announced = True
            yield {"status": "这个请求包含多个部分，正在依次处理…"}

    def _take_tool_span(self, key: str) -> int:
        """结掉这一批工具的耗时，避免重复计入。"""
        self.tools_started.pop(key, None)
        return self.tool_spans.pop(key, 0)

    def tool_progress(self, path, payload):
        payload = payload or {}
        kind = payload.get("progress")
        name = payload.get("name") or ""
        if kind == "tool_start" and name not in self.worker_tool_names:
            status = _TOOL_STATUS.get(name, "正在执行查询…")
            yield {"status": status, "tool_start": {
                "id": payload.get("id") or "", "name": name,
                "label": _TOOL_LABEL.get(name, name), "status": status,
            }}
        elif kind == "tool_result":
            content = payload.get("content") or ""
            ok = payload.get("ok") is not False and not is_failure(content)
            key = str(path[0]) if path else ""
            started = self.tools_started.get(key)
            if started is not None:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                self.tool_spans[key] = max(self.tool_spans.get(key, 0), elapsed_ms)
            yield {"tool_result": {
                "id": payload.get("id") or "", "name": name,
                "label": _TOOL_LABEL.get(name, name), "ok": ok,
                "summary": _tool_summary(name, content, ok),
            }}

    def _usage_frames(self, key: str, msg):
        usage = getattr(msg, "usage_metadata", None)
        if usage and usage.get("input_tokens") and not (
            "memory_creator" in key or "memory_updater" in key
        ):
            started = self.model_started.pop(key, None)
            span = self._take_tool_span(key)
            if span:
                yield {"tool_time": span}
            self.tools_started[key] = time.monotonic()
            yield {"usage": {
                "input": usage.get("input_tokens") or 0,
                "output": usage.get("output_tokens") or 0,
                "cache_read": (usage.get("input_token_details") or {}).get("cache_read") or 0,
                "gen_ms": int((time.monotonic() - started) * 1000) if started else 0,
            }}
        elif getattr(msg, "type", "") != "tool":
            self.model_started.setdefault(key, time.monotonic())

    def _handoff_frames(self, msg):
        calls = _worker_call_names(msg)
        if calls and not self.dispatch_counted:
            self.dispatch_counted = True
            self.dispatch_rounds += 1
            if len(calls) > 1:
                self.multiple_parts = True
                if not self.parts_announced:
                    self.parts_announced = True
                    yield {"status": f"正在同时处理 {len(calls)} 个部分…"}
            if self.dispatch_rounds == 2:
                self.multiple_parts = True
                yield {"reset": "正在把几部分整理成一份完整答案…"}

        call_id = getattr(msg, "tool_call_id", "") or ""
        if (getattr(msg, "name", "") in self.worker_tool_names
                and call_id and call_id not in self.handoffs_seen):
            self.handoffs_seen.add(call_id)
            self.dispatch_counted = False  # 这一轮派活结束了，下一轮可以再计。
            if self.multiple_parts:
                yield {"status": f"第 {len(self.handoffs_seen)} 部分已返回，正在判断还差什么…"}

    def _mark_ttft(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = (time.monotonic() - self.started_at) * 1000
            logger.info("[stream][request=%s][thread=%s] 服务端首字 %.2fs（请求：%s）",
                        self.request_id, display_thread(self.thread_id),
                        self.ttft_ms / 1000, (self.request or "")[:24])

    async def _body_frames(self, text: str, size: int = _DELTA_CHUNK):
        self._mark_ttft()
        async for frame in _chunked(text, size):
            yield frame

    async def _flush_leads(self):
        """合成答案或结束前，先发出仍在缓冲中的首段。"""
        for path, text in list(self.held_leads.items()):
            self.held_leads.pop(path, None)
            if (text or "").strip():
                async for frame in self._body_frames(text):
                    yield frame

    async def _visible_text(self, path, msg, owner: str, node: str):
        if not path:
            if node in ("compose", "refuse"):
                text = _text_of(msg)
                if text:
                    async for frame in self._flush_leads():
                        yield frame
                    async for frame in self._body_frames(text):
                        yield frame
            return

        path_str = str(path)
        if ("memory_creator" in path_str or "memory_updater" in path_str
                or getattr(msg, "type", "") == "tool"
                or owner == "supervisor" or owner not in self.worker_names):
            return

        reasoning = _reasoning_of(msg)
        if reasoning:
            if self.held_leads.pop(path_str, ""):
                logger.info("[stream][path=%s] 丢掉工具循环里的首段过程话", path_str)
            yield {"thinking": reasoning}

        text = _text_of(msg)
        if not text or self.multiple_parts:
            self.held_leads.pop(path_str, None)
            return
        if path_str not in self.lead_checked:
            self.lead_checked.add(path_str)
            if _is_process_text(text):
                return

        text = self.held_leads.pop(path_str, "") + text
        if len(text) < _LEAD_HOLD_CHARS and "\n" not in text and not text.lstrip().startswith(_BODY_MARKS):
            self.held_leads[path_str] = text
            return

        async for frame in self._body_frames(text):
            yield frame

    async def message_frames(self, path, payload):
        msg = payload[0]
        meta = payload[1] if len(payload) > 1 else {}
        key = str(path[0]) if path else ""
        for frame in self._usage_frames(key, msg):
            yield frame

        owner = _owner_of(path, meta)
        node = meta.get("langgraph_node", "")
        for frame in self._handoff_frames(msg):
            yield frame
        async for frame in self._visible_text(path, msg, owner, node):
            yield frame

    async def final_frames(self, final, error):
        async for frame in self._flush_leads():
            yield frame
        for key in list(self.tool_spans):
            span = self._take_tool_span(key)
            if span:
                yield {"tool_time": span}
        if error:
            yield error
            return

        answer = str(final.get("answer") or "")
        if self.ttft_ms is None:
            fallback = answer.strip()
            if fallback:
                async for frame in self._body_frames(fallback, _FALLBACK_CHUNK):
                    yield frame

        tail = review_suffix(final.get("review_comment", ""), bool(final.get("review_pass")))
        async for frame in _chunked(tail):
            yield frame
        event = {"done": True, "answer": answer + tail, "request_id": self.request_id}
        if final.get("session_title") and final.get("session_title_source"):
            event.update(title=final["session_title"], title_source=final["session_title_source"])
        yield event

        logger.info("[stream][request=%s][thread=%s] 本轮结束：服务端首字 %s / 整轮 %.2fs",
                    self.request_id, display_thread(self.thread_id),
                    f"{self.ttft_ms / 1000:.2f}s" if self.ttft_ms is not None else "无正文",
                    time.monotonic() - self.started_at)


async def answer_frames(parts: AsyncIterable[dict], *, request: str, request_id: str,
                        thread_id: str, started_at: float, worker_names: Collection[str],
                        worker_tool_names: Collection[str]) -> AsyncIterator[dict]:
    """投影 LangGraph v2 事件，末尾由调用者提供已提交的 final 或 error。"""
    projection = _AnswerProjection(request, request_id, thread_id, started_at,
                                   worker_names, worker_tool_names)
    for frame in projection.initial_frames():
        yield frame

    final = error = None
    async for part in parts:
        try:
            mode, path, payload = part["type"], part["ns"], part["data"]
            if mode == "error":
                error = payload
            elif mode == "final":
                final = payload
            elif mode == "custom":
                for frame in projection.tool_progress(path, payload):
                    yield frame
            else:
                async for frame in projection.message_frames(path, payload):
                    yield frame
        except Exception:
            # 跳过单条无法投影的事件。上游图迭代及收尾异常仍由调用者处理。
            continue

    async for frame in projection.final_frames(final, error):
        yield frame
