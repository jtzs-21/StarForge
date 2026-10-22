"""日志中间件 — 工具调用监控 + 模型调用日志（消息数与耗时）。"""

import logging
import logging.handlers
import os
import re
import time
import traceback
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware, AgentState, after_model, before_model
from langgraph.prebuilt.tool_node import ToolCallRequest
from starforge.core.redact import redact
from starforge.tools.contract import is_failure, tool_failure

logger = logging.getLogger("starforge")
logger.propagate = False

_trajectory_recorder: list | None = None


def set_trajectory_recorder(recorder: list | None) -> None:
    """打开/关闭轨迹录制。recorder 传 list 则开始录制，传 None 停止。"""
    global _trajectory_recorder
    _trajectory_recorder = recorder


def safe_thread(thread_id: str) -> str:
    """消毒客户端可控的 thread_id（只留安全字符并限长，防日志注入/格式破坏）。"""
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", thread_id)[:64] or "-"


def timing_prefix(request_id: str, thread_id: str) -> str:
    """`[timing][request=<uuid>][thread=<safe>]` —— 分段日志的请求归属。"""
    out = "[timing]"
    if request_id:
        out += f"[request={request_id}]"
    if thread_id:
        out += f"[thread={safe_thread(thread_id)}]"
    return out


def state_ids(state) -> tuple[str, str]:
    """从状态里取 (request_id, thread_id)；dict 与 Pydantic 两种形状都支持。"""
    if isinstance(state, dict):
        return str(state.get("request_id") or ""), str(state.get("thread_id") or "")
    return str(getattr(state, "request_id", "") or ""), \
        str(getattr(state, "thread_id", "") or "")


class _RedactingFilter(logging.Filter):
    """在所有输出处理器上脱敏完整消息及异常堆栈。"""

    def filter(self, record):
        record.msg = redact(record.getMessage(), single_line=True)
        record.args = ()
        if record.exc_info:
            record.exc_text = redact("".join(traceback.format_exception(*record.exc_info)))
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


if not logger.handlers:
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    try:
        log_dir = Path(__file__).resolve().parents[3] / "data" / "logs"
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / "starforge.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass


for _handler in logger.handlers:
    _handler.addFilter(_RedactingFilter())


def emit_progress(event: dict) -> None:
    """往流里推一条**进度事件**（`stream_mode="custom"`）。"""
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()(event)
    except Exception:
        pass


class _ToolMonitor(AgentMiddleware):
    """记录每次工具调用的参数、耗时、结果摘要（工具调用监控）。"""

    _CONTENT_LIMIT = 2000

    def _start(self, request: ToolCallRequest) -> None:
        emit_progress({"progress": "tool_start", "name": request.tool_call["name"],
                       "tool_call_id": request.tool_call.get("id", "")})

    def _record(self, request: ToolCallRequest, result, elapsed: float) -> None:
        tool_name = request.tool_call["name"]
        content = result.content if hasattr(result, "content") else str(result)
        preview = redact(content, single_line=True)[:80]
        logger.info("[tool] %s | %s → %.2fs → %s...", tool_name,
                    redact(request.tool_call.get("args", {}), single_line=True)[:100], elapsed, preview)
        if _trajectory_recorder is not None:
            _trajectory_recorder.append(
                (tool_name, dict(request.tool_call.get("args", {})), round(elapsed, 3)))
        emit_progress({"progress": "tool_result", "name": tool_name,
                       "tool_call_id": request.tool_call.get("id", ""),
                       "ok": not is_failure(str(content)), "elapsed_ms": int(elapsed * 1000),
                       "content": str(content)[:self._CONTENT_LIMIT]})

    def _failed(self, request: ToolCallRequest, exc: Exception) -> None:
        logger.error("[tool] %s | %s 调用异常: %s", request.tool_call["name"],
                     redact(request.tool_call.get("args", {}), single_line=True)[:100],
                     redact(exc, single_line=True))
        emit_progress({"progress": "tool_result", "name": request.tool_call["name"],
                       "tool_call_id": request.tool_call.get("id", ""), "ok": False,
                       "content": tool_failure("执行", exc)})

    def wrap_tool_call(self, request, handler):
        self._start(request)
        t0 = time.perf_counter()
        try:
            result = handler(request)
        except Exception as exc:
            self._failed(request, exc)
            raise
        self._record(request, result, time.perf_counter() - t0)
        return result

    async def awrap_tool_call(self, request, handler):
        self._start(request)
        t0 = time.perf_counter()
        try:
            result = await handler(request)
        except Exception as exc:
            self._failed(request, exc)
            raise
        self._record(request, result, time.perf_counter() - t0)
        return result


tool_monitor = _ToolMonitor()


def usage_line(message) -> str | None:
    """从一条模型响应里取出"用量 + 前缀缓存命中"这一行；取不到返回 None。"""
    um = getattr(message, "usage_metadata", None) or {}
    if um:
        prompt = um.get("input_tokens") or 0
        hit = (um.get("input_token_details") or {}).get("cache_read") or 0
        out = um.get("output_tokens") or 0
    else:
        usage = (getattr(message, "response_metadata", None) or {}).get("token_usage") or {}
        prompt = usage.get("prompt_tokens") or 0
        hit = usage.get("prompt_cache_hit_tokens") or 0
        out = usage.get("completion_tokens") or 0
    if not prompt:
        return None
    return (f"[usage] 输入 {prompt} tok，前缀缓存命中 {hit}（{hit / prompt * 100:.0f}%），"
            f"输出 {out} tok")


@after_model(name="usage_log")
def usage_log(state: AgentState, runtime) -> None:
    """记录每次模型调用的 token 用量，**特别是前缀缓存命中数**（只记日志，不改行为）。"""
    msgs = state.get("messages") or []
    if not msgs:
        return None
    line = usage_line(msgs[-1])
    if line:
        logger.info("%s", line)
    return None


def make_model_log(route: str):
    """工厂：生成带路由标签的模型调用日志中间件（before 记消息数，after 记耗时）。"""

    class _ModelLog(AgentMiddleware):
        name = f"model_log_{route}"

        def before_model(self, state: AgentState, runtime) -> None:
            msg_count = len(state.get("messages", []))
            logger.info("[model] %s 调用模型，当前 %d 条消息", route, msg_count)
            return None

        def wrap_model_call(self, request, handler):
            t0 = time.monotonic()
            try:
                return handler(request)
            finally:
                rid, tid = state_ids(request.state)
                logger.info("%s llm %s %.2fs",
                            timing_prefix(rid, tid), route, time.monotonic() - t0)

        async def awrap_model_call(self, request, handler):
            t0 = time.monotonic()
            try:
                return await handler(request)
            finally:
                rid, tid = state_ids(request.state)
                logger.info("%s llm %s %.2fs",
                            timing_prefix(rid, tid), route, time.monotonic() - t0)

    return _ModelLog()
