"""日志与可观测性：结构化事件 + 工具/模型监控 + LangSmith 追踪接线。"""

import json
import logging
import logging.handlers
import os
import re
import threading
import time
from contextvars import ContextVar
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware, AgentState, after_model

# 只有一个 logger。人读的文本和机器读的 JSONL 是**同一条记录的两种渲染**，
# 由两个 handler 各自格式化（官方 logging cookbook「Multiple handlers and
# formatters」：应用代码不用关心挂了几个 handler）。
logger = logging.getLogger("starforge")
logger.propagate = False

_trajectory_recorder: ContextVar[list | None] = ContextVar("trajectory_recorder", default=None)


def set_trajectory_recorder(recorder: list | None) -> None:
    """打开/关闭轨迹录制。recorder 传 list 则开始录制，传 None 停止。"""
    _trajectory_recorder.set(recorder)


def safe_thread(thread_id: str) -> str:
    """消毒客户端可控的 thread_id（只留安全字符并限长，防日志注入/格式破坏）。

    空输入返回空字符串 —— **不要**在这里换成 `-` 之类的哨兵：结构化事件里
    `"-"` 看着像个真实值，`_ContextFilter` 的 `if not getattr(record, key)`
    也会因此以为"已经有归属了"而不去补上下文，两套兜底互相掩盖。需要给人看的
    占位由 `_display_thread` 负责。
    """
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", thread_id or "")[:64]


def display_thread(thread_id: str) -> str:
    """文本渲染用的占位版本：空值显示成 `-`，方便读出"没有会话"。"""
    return safe_thread(thread_id) or "-"


def event_thread(thread_id: str) -> str:
    """写进**结构化事件**的 thread_id：消毒，但空就是空。

    不能复用 `safe_thread` 的 `-` 哨兵：下游按 thread 归并时 `"-"` 会被当成
    一个真实会话，而 `_ContextFilter` 的"已有值就不补"也会被它骗过去。
    """
    return safe_thread(thread_id)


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


# ── 请求上下文（contextvars + Filter）──────────────────────────────────────
# 官方 cookbook「Adding contextual information to your logging output / Use of
# contextvars」：在入口 `ContextVar.set()` 一次，由 Filter 注入到每条 LogRecord，
# 而不是每个调用点手写一遍归属。手写是可靠的敌人 —— 实测漏传两次，jev 2201 条
# 事件的 request_id 全空、专家图的 thread_id 记成 '-'。

_log_context: ContextVar[dict] = ContextVar("starforge_log_context", default={})


def bind_context(request_id: str = "", thread_id: str = ""):
    """在当前协程上下文里绑定本轮的归属；返回 token，用 `reset_context` 还原。"""
    ctx = dict(_log_context.get())
    if request_id:
        ctx["request_id"] = request_id
    if thread_id:
        ctx["thread_id"] = safe_thread(thread_id)
    return _log_context.set(ctx)


def reset_context(token) -> None:
    """还原 `bind_context` 之前的上下文（token 不可用时就清空）。"""
    try:
        _log_context.reset(token)
    except (ValueError, RuntimeError, TypeError):
        _log_context.set({})


def bound_context() -> dict:
    """当前协程上下文里绑定的归属（没绑就是空 dict）。"""
    return dict(_log_context.get())


class _ContextFilter(logging.Filter):
    """把 contextvars 里的归属补进 LogRecord；调用点显式传的值优先。

    必须挂在**每个 handler** 上，不能挂在 logger 上：子 logger 传播上来的记录
    只经过父 logger 的 handler，**不经过父 logger 的 filter**（实测：父 logger
    挂了 filter，`p.child.info()` 的记录不会触发它）。我们所有模块都用
    `getLogger(__name__)`，记录几乎全是传播上来的，filter 一旦挂错位置就形同虚设。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        for key, value in _log_context.get().items():
            if not getattr(record, key, None):
                setattr(record, key, value)
        return True


# ── 结构化事件：一条日志，两种渲染 ────────────────────────────────────────
# 应用代码只写**一次** `logger.info(...)`，文本 handler 渲染成人读格式，JSON
# handler 渲染成 JSONL。cookbook「Multiple handlers and formatters」：挂几个
# handler 是配置问题，调用代码保持不变。

def log_event(event: str, msg: str | None = None, *, level: int = logging.INFO,
              **fields) -> None:
    """记一条带结构化字段的事件。

    文本日志与 JSONL 事件由**同一个 LogRecord** 渲染而来，不会各写一遍、
    也不会因为改了格式一边对一边错（历史上事件行曾带上文本时间戳前缀，
    导致 JSONL 整个不可解析）。

    `msg` 缺省时用事件名，保证文本日志也有可读内容。
    """
    # `level` 在本项目里太容易被当成数据字段传进来（记忆 L2/L3、缓存层级都在
    # 用这个说法）。传成字符串时 `logger.log()` 会抛 TypeError，而兜底那行若
    # 继续用同一个坏值就会**二次抛出、打到调用点** —— 安全网在它该接住的那类
    # 输入上恰好是漏的。入口先归一化。
    if not isinstance(level, int) or isinstance(level, bool):
        level = logging.INFO

    text = msg if msg is not None else event
    # 撞上 LogRecord 内置属性名（message/name/created/args/module...）时
    # `logging` 的 `extra=` 会直接抛 KeyError；撞上 formatter 自己的输出键
    # （ts/level/logger）则会被静默跳过。两种都在这里前置拦下。
    clash = sorted(fields.keys() & _RESERVED)
    if clash:
        # 只丢撞名的键，其余照写：少一个字段远好过整条链路的事件集体消失。
        # 告警本身也带 `event`，保证按 event 过滤的下游同样看得见它。
        # 注意**不要**抬高下面那条事件的 level：它是正常事件，只是缺了一个键；
        # 已经有独立的 log_clash 告警了，再抬一次会让"按 level 告警"的规则误报。
        keep = {k: v for k, v in fields.items() if k not in _RESERVED}
        logger.warning("[log] 字段名撞上 LogRecord 内置属性，已丢弃: %s"
                       "（原事件 %s：%s）", clash, event, text,
                       extra={"event": "log_clash", "dropped": clash,
                              "original_event": event, **keep})
    # `event` 等键必须走 `extra`：写进 `msg` 就只能靠正则再抠出来。
    extra = {k: v for k, v in fields.items() if k not in _RESERVED}
    extra["event"] = event
    try:
        logger.log(level, text, extra=extra)
    except Exception as exc:     # 兜底：真漏网了也要留痕，不静默
        logger.warning("[log] 写入事件 %s 失败（%s），已退化为纯文本",
                       event, type(exc).__name__,
                       extra={"event": "log_clash", "original_event": event})
        # 必须用**确定可用**的 level：坏值害了一次，不能再害第二次。
        logger.log(logging.INFO, text)


# ── 日志落地 ──────────────────────────────────────────────────────────────

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
_ROTATE_BYTES = 5 * 1024 * 1024
_ROTATE_COUNT = 5
# 事件文件单独放宽：合并之后它**不再只装事件**，同一份流量里普通日志也会进来，
# 单位流量的字节数比纯事件时代高一个量级（实测测试流量下是文本的 1.9 倍）。
# 沿用 5MB 会让轮转频繁得多，而 bench 只读当前文件，时间窗一旦跨过轮转点就会
# 静默少数据。
_EVENT_ROTATE_BYTES = 20 * 1024 * 1024

# 不能当成事件业务字段的名字，分两类，合在一起由 `log_event` 在写入前拦下：
#
# 1. `logging` 自己占用的（撞了 `extra=` 直接抛 KeyError）；
# 2. `_JsonFormatter` 自己输出的（ts/level/logger/message/event/exc）。
#    只列第一类的话，撞第二类会**完全无声** —— 字段既没写进 JSON、也没有告警，
#    而 formatter 里那句 `key in out` 会悄悄跳过它。
_RESERVED = frozenset({
    # logging 内部
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "taskName", "message", "asctime",
    # formatter 自己的输出键
    "ts", "level", "logger", "event", "exc",
})


class _JsonFormatter(logging.Formatter):
    """把 LogRecord 渲染成一行 JSON（JSONL）。

    正文取 `record.getMessage()`；业务字段全部来自 `extra=`，所以**字段名是显式
    的**，解析方按 key 取，不依赖排版。`level` / `logger` 是白送的 —— 文本
    formatter 用得到，JSON 这边同时也是现成的过滤维度。
    """

    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": record.created,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # `event` 只在调用点显式给出时才写：普通文本日志不是"事件"，把整段正文
        # 塞进 event 会让 field 变成不可聚合的随意字符串。
        # `event` 在 `_RESERVED` 里（它是 formatter 的输出键），所以这里单独取。
        event = getattr(record, "event", None)
        if event:
            out["event"] = event
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            out[key] = value
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        try:
            return json.dumps(out, ensure_ascii=False, default=_safe_str)
        except Exception:
            # 序列化不了也不能把请求打挂 —— 退回最小事件
            return json.dumps({"ts": record.created, "level": record.levelname,
                               "event": out.get("event"), "error": "unserializable"})


def _safe_str(obj) -> str:
    """`default=` 的兜底：连 `__repr__` 都可能抛，所以再包一层。"""
    try:
        return str(obj)[:200]
    except Exception:
        return f"<{type(obj).__name__}>"


def _log_dir() -> Path:
    """日志目录。`STARFORGE_LOG_DIR` 可覆盖（测试用它隔离，别往生产日志里灌）。"""
    override = (os.environ.get("STARFORGE_LOG_DIR") or "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / "data" / "logs"


def _build_handlers(text_fmt: logging.Formatter) -> list[logging.Handler]:
    """造一套 handler：控制台 + 文本文件 + JSONL 文件。"""
    handlers: list[logging.Handler] = []

    console = logging.StreamHandler()
    console.setFormatter(text_fmt)
    handlers.append(console)

    dir_ = _log_dir()
    try:
        os.makedirs(dir_, exist_ok=True)
    except OSError:
        dir_ = None
    if dir_ is None:
        return handlers

    # 人读
    try:
        fh = logging.handlers.RotatingFileHandler(
            dir_ / "starforge.log", maxBytes=_ROTATE_BYTES,
            backupCount=_ROTATE_COUNT, encoding="utf-8")
        fh.setFormatter(text_fmt)
        handlers.append(fh)
    except OSError:
        pass

    # 机器读：JSONL（不挂控制台，事件是给机器看的）
    try:
        jh = logging.handlers.RotatingFileHandler(
            dir_ / "starforge.events.jsonl", maxBytes=_EVENT_ROTATE_BYTES,
            backupCount=_ROTATE_COUNT, encoding="utf-8")
        jh.setFormatter(_JsonFormatter())
        handlers.append(jh)
    except OSError:
        pass
    return handlers


def _adopt_root(handlers: list[logging.Handler], root: logging.Logger) -> bool:
    """把 `handlers` 挂到 root 上，让第三方库的日志也进同一套文件。

    三个约束，每条都有具体理由：

    - **root 已被占用就让位**：uvicorn / pytest / 用户自己的 logging 配置接管
      时，我们不该往别人的 root 上再挂一遍。
    - **只挂文件 handler**：控制台那一条已经在 `starforge` 上挂过了，再挂到
      root 会让每条第三方日志喷两遍。
    - **不动 root 的 level**：默认 WARNING 正好够 —— LangGraph 的 checkpoint、
      节点、反序列化告警都是 WARNING。提到 INFO 会把 httpx 每个请求一行、
      redis、urllib3 的 INFO 全收进来，一轮多专家请求下来多出几十行，而且
      `.log` 和 `.jsonl` 各来一份。真要 HTTP 明细，单独给 httpx 开 INFO。

    返回**是否真的挂上了东西**。注意不能"没被占用就 return True"：日志目录建
    不出来（权限不足、只读盘）时 `_build_handlers` 只剩控制台那一个，循环里
    会被全部跳过，root 还是空的 —— 那时必须返回 False，否则调用方会打印
    "第三方库告警已写入"而实际上它们仍然只打 stderr。

    纯函数（除了改传入的 root），可直接喂输入测试。
    """
    if root.handlers:
        return False
    added = 0
    for handler in handlers:
        if isinstance(handler, logging.StreamHandler) and not \
                isinstance(handler, logging.FileHandler):
            continue
        root.addHandler(handler)
        added += 1
    return bool(added)


def configure_logging() -> None:
    """装配日志：**一份** handler，同时挂在 `starforge` 与 root 上。

    对应 cookbook「Multiple handlers and formatters」：调用代码不关心挂了几个
    handler。这里有两条要求：

    - 文本渲染与控制台、`.log` 绑定；JSON 渲染与 `.jsonl` 绑定 —— 一次日志
      调用产出两种格式，但每种格式只写一个文件。
    - `logging.getLogger("starforge")` 只收星火自己的记录；LangGraph / httpx
      等第三方库走 root。root 不挂 handler 时它们只经 `lastResort` 打到 stderr，
      JSONL 里一条都没有。所以同一份 handler 也挂到 root 上。

    **必须共享同一批 handler 实例**：给两个 logger 各造一份，同一个文件上就有
    两个 `RotatingFileHandler` 各自计数、各自轮转，会互相截断。
    """
    if getattr(logger, "_starforge_configured", False):
        return
    logger.setLevel(logging.INFO)

    text_fmt = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)
    handlers = _build_handlers(text_fmt)

    # 归属注入必须挂在每个 handler 上：子 logger 传播上来的记录会经过父 logger
    # 的 handler，但**不经过父 logger 的 filter**（见 `_ContextFilter` 说明）。
    for handler in handlers:
        handler.addFilter(_ContextFilter())
        logger.addHandler(handler)

    if _adopt_root(handlers, logging.getLogger()):
        logger.info("[log] root logger 为空，第三方库告警一并写入同一套文件"
                    "（root 保持 WARNING，不收第三方 INFO）")
    elif not any(isinstance(h, logging.FileHandler) for h in handlers):
        # 日志目录建不出来（权限/只读盘）：只剩控制台。要说出来，否则第三方
        # 告警"没有落盘"这件事在日志里完全无迹可寻。
        logger.warning("[log] 无法创建日志目录 %s，只输出到控制台；"
                       "第三方库告警不会落盘", _log_dir())

    logger._starforge_configured = True  # type: ignore[attr-defined]


configure_logging()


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
        emit_progress({"progress": "tool_start", "name": request.tool_call["name"],
                       "id": request.tool_call.get("id", "")})

    def _record(self, request, result, elapsed: float, state=None) -> None:
        tool_name = request.tool_call["name"]
        args = dict(request.tool_call.get("args", {}))
        content = result.content if hasattr(result, "content") else str(result)
        preview = str(content)[:80].replace("\n", " ")
        rid, tid = _ids_from(state) if state is not None else ("", "")
        # 一次写入：文本 handler 渲染成上面这行，JSON handler 渲染成结构化事件
        log_event("tool", f"[tool] {tool_name} | {str(args)[:100]} → "
                          f"{elapsed:.2f}s → {preview}...",
                  tool=tool_name, ms=round(elapsed * 1000, 1), ok=True,
                  request_id=rid, thread_id=event_thread(tid),
                  chars=len(str(content)))
        recorder = _trajectory_recorder.get()
        if recorder is not None:
            recorder.append(
                (tool_name, args, round(elapsed, 3)))
        emit_progress({"progress": "tool_result", "name": tool_name,
                       "id": request.tool_call.get("id", ""),
                       "content": str(content)[:self._CONTENT_LIMIT]})

    def _failed(self, request, exc: Exception, elapsed: float = 0.0, state=None) -> None:
        # 异常也要结束对应的进度项；不把异常文本推给浏览器。
        emit_progress({"progress": "tool_result", "name": request.tool_call["name"],
                       "id": request.tool_call.get("id", ""), "ok": False})
        args = dict(request.tool_call.get("args", {}))
        rid, tid = _ids_from(state) if state is not None else ("", "")
        log_event("tool", f"[tool] {request.tool_call['name']} | "
                          f"{str(args)[:100]} 调用异常: {exc}",
                  level=logging.ERROR,
                  tool=request.tool_call["name"],
                  ms=round(elapsed * 1000, 1), ok=False,
                  error=type(exc).__name__, request_id=rid,
                  thread_id=event_thread(tid))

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
    """取 (request_id, thread_id)：state → runtime.context → contextvars。

    专家图的状态里可能没有这两个字段（或为空），`context=` 一定带着本轮归属；
    再不够就落到入口 `bind_context()` 绑的上下文里 —— 三层兜底，不给"漏传"留缝。
    """
    rid, tid = state_ids(state)
    if rid and tid:
        return rid, tid
    ctx = getattr(runtime, "context", None) if runtime is not None else None
    if ctx is not None:
        rid = rid or str(getattr(ctx, "request_id", "") or "")
        tid = tid or str(getattr(ctx, "thread_id", "") or "")
    if not (rid and tid):
        bound = _log_context.get()
        rid = rid or str(bound.get("request_id") or "")
        tid = tid or str(bound.get("thread_id") or "")
    return rid, tid


@after_model(name="usage_log")
def usage_log(state: AgentState, runtime=None) -> None:
    """记录每次模型调用的 token 用量，**特别是前缀缓存命中数**（只记日志，不改行为）。"""
    msgs = state.get("messages") or []
    if not msgs:
        return None
    line = usage_line(msgs[-1])
    if line:
        nums = _usage_numbers(msgs[-1]) or {}
        rid, tid = _ids_from(state, runtime)
        log_event("usage", line, request_id=rid, thread_id=event_thread(tid), **nums)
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
            log_event("llm",
                      f"{timing_prefix(rid, tid)} llm {route} {elapsed:.2f}s",
                      route=route, ms=round(elapsed * 1000, 1),
                      request_id=rid, thread_id=event_thread(tid))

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


def _anonymizer_attached(client) -> bool:
    """确认这个 client 真的挂着我们的脱敏回调（而不是"看起来像"）。"""
    fn = getattr(client, "_anonymizer", None)
    if not callable(fn):
        return False
    probe = fn({"probe": "secret-text"})
    # 脱敏后的结构里不能残留原文 —— 读属性不���证明它在工作，得看它的输出。
    return "secret-text" not in json.dumps(probe, ensure_ascii=False, default=str)


def _install_traced_client(client) -> list[str]:
    """把带脱敏的 client 装到 tracer 读取的各个位置上。

    **三条入口并不平等**（读 SDK 源码 + 对照实验确认，见
    `test_which_entry_point_actually_redacts`）：

    - `run_trees._CLIENT` —— 有效。`RunTree` 拿不到 client 时走
      `get_cached_client()` 读它；LangChain 的 tracer 也走这条。
    - `_context._CLIENT`（ContextVar）—— 有效，但**只在同一上下文里**。
      `configure_tracing()` 跑在 lifespan 那个 task 里，请求 task 是兄弟；
      `asyncio.create_task` 会复制上下文，所以生产上通常也拿得到。
    - `_context._GLOBAL_CLIENT` —— **运行期赋值是空转**。整个包只有
      `run_trees.py: _CLIENT = _context._GLOBAL_CLIENT` 一处读它，那是
      **import 时求值一次**。单独设它，正文裸传（实测）。

    保留三处是为了对上游变更做纵深防御，但**清理时绝不能删有效的那两条**。
    """
    installed: list[str] = []
    try:
        import langsmith.run_trees as _rt

        if not hasattr(_rt, "_CLIENT"):
            raise AttributeError(
                "langsmith.run_trees._CLIENT 不存在（上游可能改名了）")
        _rt._CLIENT = client
        installed.append("run_trees._CLIENT")
    except Exception as exc:
        logger.warning("[trace] 无法挂载到 run_trees._CLIENT: %s", exc)

    try:
        import langsmith._internal._context as _lsctx

        # ContextVar 必须 set 到当前上下文；`_GLOBAL_CLIENT` 管不到已存在
        # 的调用栈，两个都要设。
        _lsctx._CLIENT.set(client)
        _lsctx._GLOBAL_CLIENT = client
        installed.append("_context._CLIENT")
    except Exception as exc:
        logger.warning("[trace] 无法挂载到 _context._CLIENT: %s", exc)

    return installed


def _disable_upstream_tracing() -> None:
    """把我们这一侧失败**同步到 SDK 那一侧**：让它自己也别再建 run。

    只把 `_TRACING_ACTIVE` 置 False 是不够的：LangChain 的 tracer 不看我们的
    标志，它走 `langsmith.utils.tracing_is_enabled()`，判据是
    `_context._GLOBAL_TRACING_ENABLED`（contextvar 覆盖之后）再退回
    `LANGSMITH_TRACING` 环境变量。两处都不动的话，SDK 照常建 run，而
    `run_trees._CLIENT` 仍是 None —— `get_cached_client()` 会**懒建一个没挂
    anonymizer 的默认 client**，正文照样上传，日志却写着"追踪不启用"。

    `_GLOBAL_TRACING_ENABLED` 比环境变量先被检查，设它最有效；环境变量一并
    改掉，防止别处重新读取。

    环境变量只在**当前仍然为 true** 时才改，避免把调用方原本没开的状态也
    写成一堆 `false`（那会让测试之间互相污染，也难以判断是谁改的）。
    """
    try:
        import langsmith._internal._context as _lsctx

        _lsctx._GLOBAL_TRACING_ENABLED = False
        # contextvar 版本覆盖当前上下文里的判断
        if hasattr(_lsctx, "_TRACING_ENABLED"):
            _lsctx._TRACING_ENABLED.set(False)
    except Exception as exc:
        logger.warning("[trace] 无法关闭 SDK 侧追踪开关: %s", exc)
    for var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        if (os.environ.get(var) or "").strip().lower() == "true":
            os.environ[var] = "false"


def configure_tracing() -> bool:
    """按环境变量决定是否开启 LangSmith 追踪；返回最终是否开启。

    **失败即关闭**：脱敏是隐私控制，任何一步接不上都必须关掉追踪并明确报告，
    绝不能"没接上却说接上了"。失败时连 SDK 那一侧的开关一起关
    （见 `_disable_upstream_tracing`），否则它仍会建 run 并裸传正文。
    """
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

            client = Client(anonymizer=_anonymize)

            # 1) 先验证脱敏本身是活的 —— 接不上就别开。
            if not _anonymizer_attached(client):
                logger.error("[trace] 脱敏回调自检失败，**追踪不启用**"
                             "（否则正文会原样上传）")
                _disable_upstream_tracing()
                return False

            # 2) 装到 SDK 读取的每个入口，并确认每个都成功。
            installed = _install_traced_client(client)
            if installed != ["run_trees._CLIENT", "_context._CLIENT"]:
                logger.error("[trace] 脱敏 client 未能挂到全部入口（仅 %s），"
                             "**追踪不启用**", installed or "无")
                _disable_upstream_tracing()
                return False

            _TRACING_ACTIVE = True
            logger.info("[trace] LangSmith 追踪已开启（正文不外传，只传结构与时序）")
            return True
        except Exception as exc:
            logger.warning("[trace] 初始化 LangSmith 失败，追踪不启用: %s", exc)
            _disable_upstream_tracing()
            return False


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


def flush_tracing() -> None:
    """把队列里的 trace 冲刷出去（进程退出前调用）。

    `wait_for_all_tracers()` 本身不接受超时参数，所以这里也不收 —— 收一个
    用不上的 `timeout` 只会让人以为可以限时。
    """
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception:
        pass
