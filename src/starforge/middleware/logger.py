"""日志与可观测性：结构化事件 + 工具/模型监控 + LangSmith 追踪接线。"""

import json
import logging
import logging.handlers
import os
import re
import threading
import time
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware, AgentState, after_model

logger = logging.getLogger("starforge")
logger.propagate = False

# 结构化事件日志：一行一条 JSON，供 bench / 离线分析用；人读的文本日志走另一个 logger。
events_logger = logging.getLogger("starforge.events")
events_logger.propagate = False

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


# ── 结构化事件 ────────────────────────────────────────────────────────────
# 文本日志的格式是**隐性契约**（bench 用正则解析它，改一个字就会静默失准）。
# 所以另起一条 JSONL 通道：字段名是显式的，解析方按 key 取，不依赖排版。

def emit_event(event: str, **fields) -> None:
    """写一条结构化事件（JSONL）。字段保持扁平、只放可序列化的小值。"""
    record = {"ts": time.time(), "event": event}
    record.update(fields)
    try:
        line = json.dumps(record, ensure_ascii=False, default=_safe_str)
    except Exception:
        # 序列化不了就退回最小事件，绝不让日志本身把请求打挂
        line = json.dumps({"ts": record["ts"], "event": event,
                           "error": "unserializable"})
    try:
        events_logger.info(line)
    except Exception:
        pass


def _safe_str(obj) -> str:
    """`default=` 的兜底：连 `__repr__` 都可能抛，所以再包一层。"""
    try:
        return str(obj)[:200]
    except Exception:
        return f"<{type(obj).__name__}>"


def event_span(event: str, **fields):
    """上下文管理器：记一条带 `ms` 的耗时事件（异常也会记，带 `ok=false`）。"""
    return _EventSpan(event, fields)


class _EventSpan:
    """计时上下文：正常结束记 `ok=true`，异常记 `ok=false` 并继续抛。"""

    def __init__(self, event: str, fields: dict):
        self._event = event
        self._fields = fields
        self._t0 = 0.0

    def __enter__(self):
        self._t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        fields = dict(self._fields)
        fields["ms"] = round((time.monotonic() - self._t0) * 1000, 1)
        fields["ok"] = exc_type is None
        if exc is not None:
            fields["error"] = type(exc).__name__
        emit_event(self._event, **fields)
        return False


# ── 日志落地 ──────────────────────────────────────────────────────────────

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
_ROTATE_BYTES = 5 * 1024 * 1024
_ROTATE_COUNT = 5


def _log_dir() -> Path:
    """日志目录。`STARFORGE_LOG_DIR` 可覆盖（测试用它隔离，别往生产日志里灌）。"""
    override = (os.environ.get("STARFORGE_LOG_DIR") or "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / "data" / "logs"


def _install_handlers(target: logging.Logger, filename: str, *,
                      fmt: str = _LOG_FORMAT, console_out: bool = True) -> None:
    """给一个 logger 挂（可选）控制台 + 轮转文件；重复调用不会重复挂。"""
    if target.handlers:
        return
    target.setLevel(logging.INFO)
    formatter = logging.Formatter(fmt, datefmt=_LOG_DATEFMT)
    if console_out:
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        target.addHandler(console)
    try:
        log_dir = _log_dir()
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / filename,
            maxBytes=_ROTATE_BYTES,
            backupCount=_ROTATE_COUNT,
            encoding="utf-8",
        )
        fh.setFormatter(formatter)
        target.addHandler(fh)
    except OSError:
        pass


_install_handlers(logger, "starforge.log")
# 事件文件必须是**合法 JSONL**：一行一个 JSON 对象，不能带时间戳前缀。
# 正文里已经有 `ts`，前缀是冗余；挂了前缀，jq / pandas / Loki 全都读不了。
# 也不挂控制台：事件的读方是机器，人读文本日志那一条就够了。
_install_handlers(events_logger, "starforge.events.jsonl",
                  fmt="%(message)s", console_out=False)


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

    def _start(self, request) -> None:
        emit_progress({"progress": "tool_start", "name": request.tool_call["name"]})

    def _record(self, request, result, elapsed: float, state=None) -> None:
        tool_name = request.tool_call["name"]
        args = dict(request.tool_call.get("args", {}))
        content = result.content if hasattr(result, "content") else str(result)
        preview = str(content)[:80].replace("\n", " ")
        logger.info("[tool] %s | %s → %.2fs → %s...", tool_name,
                    str(args)[:100], elapsed, preview)
        rid, tid = _ids_from(state) if state is not None else ("", "")
        emit_event("tool", tool=tool_name, ms=round(elapsed * 1000, 1), ok=True,
                   request_id=rid, thread_id=safe_thread(tid),
                   chars=len(str(content)))
        if _trajectory_recorder is not None:
            _trajectory_recorder.append(
                (tool_name, args, round(elapsed, 3)))
        emit_progress({"progress": "tool_result", "name": tool_name,
                       "content": str(content)[:self._CONTENT_LIMIT]})

    def _failed(self, request, exc: Exception, elapsed: float = 0.0, state=None) -> None:
        args = dict(request.tool_call.get("args", {}))
        logger.error("[tool] %s | %s 调用异常: %s", request.tool_call["name"],
                     str(args)[:100], exc)
        rid, tid = _ids_from(state) if state is not None else ("", "")
        emit_event("tool", tool=request.tool_call["name"],
                   ms=round(elapsed * 1000, 1), ok=False,
                   error=type(exc).__name__, request_id=rid,
                   thread_id=safe_thread(tid))

    def _run(self, request, handler, state):
        self._start(request)
        t0 = time.monotonic()
        try:
            result = handler(request)
        except Exception as exc:
            self._failed(request, exc, time.monotonic() - t0, state)
            raise
        self._record(request, result, time.monotonic() - t0, state)
        return result

    def wrap_tool_call(self, request, handler):
        return self._run(request, handler, getattr(request, "state", None))

    async def awrap_tool_call(self, request, handler):
        self._start(request)
        t0 = time.monotonic()
        try:
            result = await handler(request)
        except Exception as exc:
            self._failed(request, exc, time.monotonic() - t0,
                         getattr(request, "state", None))
            raise
        self._record(request, result, time.monotonic() - t0,
                     getattr(request, "state", None))
        return result


tool_monitor = _ToolMonitor()


def _usage_numbers(message) -> dict | None:
    """从一条模型响应里取出用量三元组；取不到返回 None。"""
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
    return {"input": prompt, "cache_read": hit, "output": out}


def usage_line(message) -> str | None:
    """从一条模型响应里取出"用量 + 前缀缓存命中"这一行；取不到返回 None。"""
    nums = _usage_numbers(message)
    if nums is None:
        return None
    return (f"[usage] 输入 {nums['input']} tok，前缀缓存命中 {nums['cache_read']}"
            f"（{nums['cache_read'] / nums['input'] * 100:.0f}%），"
            f"输出 {nums['output']} tok")


def _ids_from(state, runtime=None) -> tuple[str, str]:
    """取 (request_id, thread_id)：先看 state，再回落 runtime.context。

    专家图的状态里可能没有这两个字段（或为空），而 `context=` 一定带着本轮归属。
    """
    rid, tid = state_ids(state)
    if rid and tid:
        return rid, tid
    ctx = getattr(runtime, "context", None) if runtime is not None else None
    if ctx is not None:
        rid = rid or str(getattr(ctx, "request_id", "") or "")
        tid = tid or str(getattr(ctx, "thread_id", "") or "")
    return rid, tid


@after_model(name="usage_log")
def usage_log(state: AgentState, runtime=None) -> None:
    """记录每次模型调用的 token 用量，**特别是前缀缓存命中数**（只记日志，不改行为）。"""
    msgs = state.get("messages") or []
    if not msgs:
        return None
    line = usage_line(msgs[-1])
    if line:
        logger.info("%s", line)
        nums = _usage_numbers(msgs[-1]) or {}
        rid, tid = _ids_from(state, runtime)
        emit_event("usage", request_id=rid, thread_id=safe_thread(tid), **nums)
    return None


def make_model_log(route: str):
    """工厂：生成带路由标签的模型调用日志中间件（before 记消息数，after 记耗时）。"""

    class _ModelLog(AgentMiddleware):
        name = f"model_log_{route}"

        def before_model(self, state: AgentState, runtime) -> None:
            msg_count = len(state.get("messages", []))
            logger.info("[model] %s 调用模型，当前 %d 条消息", route, msg_count)
            return None

        def _done(self, request, elapsed: float) -> None:
            rid, tid = _ids_from(request.state, getattr(request, "runtime", None))
            logger.info("%s llm %s %.2fs",
                        timing_prefix(rid, tid), route, elapsed)
            emit_event("llm", route=route, ms=round(elapsed * 1000, 1),
                       request_id=rid, thread_id=safe_thread(tid))

        def wrap_model_call(self, request, handler):
            t0 = time.monotonic()
            try:
                return handler(request)
            finally:
                self._done(request, time.monotonic() - t0)

        async def awrap_model_call(self, request, handler):
            t0 = time.monotonic()
            try:
                return await handler(request)
            finally:
                self._done(request, time.monotonic() - t0)

    return _ModelLog()


# ── LangSmith 追踪 ────────────────────────────────────────────────────────
# 追踪默认关闭（`LANGSMITH_TRACING=false`）：它会把 prompt/回答/工具参数原样上传。
# 打开时我们只传"结构 + 耗时 + 用量"，正文由这里的 hide 回调挡掉。

_tracing_configured = False
_tracing_lock = threading.Lock()


# anonymizer 会同时作用于 inputs / outputs / metadata / error。
# metadata 里的这几个键是**归组与检索用的**，抹掉就等于丢掉 thread/run 的归属，
# 所以显式保留；其余仍然只留形状。
_KEEP_METADATA_KEYS = frozenset({
    "thread_id", "session_id", "run_id", "trace_id", "request_id",
    "user_id", "ls_provider", "ls_model_name", "ls_run_depth",
    "ls_step", "ls_agent_type", "checkpoint_ns", "langgraph_node",
    "langgraph_step", "langgraph_triggers", "langgraph_path",
})


def _anonymize(payload):
    """追踪脱敏：只保留键的形状，丢掉所有正文（记忆块、报告动辄上万字）。

    用 `anonymizer` 而不是 `hide_inputs`：后者只在 `create_run` 那条路径生效，
    LangChain 的 tracer 走 `RunTree.post()`，实测 `hide_inputs` 拦不住。
    """
    return _shape_only(payload, keep_keys=_KEEP_METADATA_KEYS)


def _shape_only(value, depth: int = 0, keep_keys=frozenset()):
    """把任意结构压成"有哪些键"的形状，最多两层，超出就记类型。"""
    if depth >= 2:
        if isinstance(value, str):
            return f"<str[{len(value)}]>"
        if isinstance(value, bytes):
            return f"<{len(value)}b>"
        if isinstance(value, (list, tuple)):
            return f"<list[{len(value)}]>"
        if isinstance(value, dict):
            return f"<dict[{len(value)}]>"
        return f"<{type(value).__name__}>"
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            name = str(key)
            # 归属键原样保留（它们是短标识符，不含正文）
            if name in keep_keys and isinstance(item, (str, int, float, bool, type(None))):
                out[name] = item
            else:
                out[name] = _shape_only(item, depth + 1, keep_keys)
        return out
    if isinstance(value, (list, tuple)):
        return [_shape_only(v, depth + 1, keep_keys) for v in value[:3]]
    if isinstance(value, str):
        return f"<str[{len(value)}]>"
    return value if isinstance(value, (int, float, bool, type(None))) else \
        f"<{type(value).__name__}>"


def configure_tracing() -> bool:
    """按环境变量决定是否开启 LangSmith 追踪；返回最终是否开启。"""
    global _tracing_configured, _TRACING_ACTIVE
    with _tracing_lock:
        if _tracing_configured:
            return _TRACING_ACTIVE
        _tracing_configured = True

        enabled = (os.environ.get("LANGSMITH_TRACING") or "").strip().lower() == "true"
        if not enabled:
            return False
        if not (os.environ.get("LANGSMITH_API_KEY") or "").strip():
            logger.warning("[trace] LANGSMITH_TRACING=true 但没有 API key，追踪不启用")
            return False

        try:
            from langsmith import Client

            # 用项目自己的单例替换 SDK 默认实例，挂上脱敏回调。
            client = Client(anonymizer=_anonymize)
            # tracer 实际读的是 `run_trees._CLIENT`（模块级全局），
            # `_context._CLIENT` 只是 contextvar，设它管不到已有调用栈。
            import langsmith.run_trees as _rt

            _rt._CLIENT = client
            try:
                import langsmith._internal._context as _lsctx

                _lsctx._GLOBAL_CLIENT = client
            except Exception:
                pass
            _TRACING_ACTIVE = True
            logger.info("[trace] LangSmith 追踪已开启（正文不外传，只传结构与时序）")
            return True
        except Exception as exc:
            logger.warning("[trace] 初始化 LangSmith 失败，追踪不启用: %s", exc)
            return False


def _tracing_enabled() -> bool:
    """追踪当前是否真的在工作（供测试与诊断）。"""
    return _TRACING_ACTIVE


def tracing_policy():
    """节点的 trace 策略：保留 span 与耗时，丢掉 payload。"""
    from langchain.agents.middleware import TracePolicy, omit_payload

    return TracePolicy(process_inputs=omit_payload, process_outputs=omit_payload)


_TRACING_ACTIVE = False


def tracing_active() -> bool:
    """追踪是否已启用（`configure_tracing()` 决定，之后只读）。"""
    return _TRACING_ACTIVE


def traceable(name: str, run_type: str = "chain"):
    """给业务函数埋点；追踪关闭时**完全不包装**，调用开销为零。"""

    def decorate(fn):
        state = {"wrapped": None}

        def resolve():
            if state["wrapped"] is not None:
                return state["wrapped"]
            if not _TRACING_ACTIVE:
                state["wrapped"] = fn
                return fn
            try:
                from langsmith import traceable as _t

                state["wrapped"] = _t(run_type=run_type, name=name)(fn)
            except Exception:
                state["wrapped"] = fn
            return state["wrapped"]

        if _is_async(fn):
            async def awrapper(*args, **kwargs):
                return await resolve()(*args, **kwargs)

            awrapper.__name__ = getattr(fn, "__name__", name)
            awrapper.__doc__ = getattr(fn, "__doc__", None)
            return awrapper

        def wrapper(*args, **kwargs):
            return resolve()(*args, **kwargs)

        wrapper.__name__ = getattr(fn, "__name__", name)
        wrapper.__doc__ = getattr(fn, "__doc__", None)
        return wrapper

    return decorate


def _is_async(fn) -> bool:
    import inspect

    return inspect.iscoroutinefunction(fn)


def flush_tracing(timeout: float | None = None) -> None:
    """把队列里的 trace 冲刷出去（进程退出前调用）。"""
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception:
        pass
