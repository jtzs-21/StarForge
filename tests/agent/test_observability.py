"""可观测性：一条记录两种渲染、追踪开关、trace 脱敏（全部离线）。"""

import asyncio
import json
import logging

import pytest

import starforge.middleware.logger as L


# ── 一条日志，两种渲染 ────────────────────────────────────────────────────
# 官方 logging cookbook「Multiple handlers and formatters」：挂几个 handler 是
# 配置问题，应用代码的调用保持不变。所以这里测的是**同一个 LogRecord** 被两个
# formatter 各自渲染，而不是"写两遍"。

def _capture(monkeypatch):
    """同时抓文本渲染与 JSON 渲染（各自一个 handler，挂同一个 logger）。"""
    text: list[str] = []
    jsonl: list[str] = []

    class _TextH(logging.Handler):
        def emit(self, record):
            text.append(record.getMessage())

    class _JsonH(logging.Handler):
        def __init__(self):
            super().__init__()
            self.setFormatter(L._JsonFormatter())

        def emit(self, record):
            jsonl.append(self.format(record))

    monkeypatch.setattr(L.logger, "handlers", list(L.logger.handlers))
    th, jh = _TextH(), _JsonH()
    L.logger.addHandler(th)
    L.logger.addHandler(jh)
    return text, jsonl


def test_one_log_call_feeds_both_renderings(monkeypatch):
    """一次 `log_event` → 文本行 + JSON 行，来自**同一条记录**。"""
    text, jsonl = _capture(monkeypatch)
    L.log_event("tool", "[tool] search_web → 1.00s", tool="search_web", ms=1000)

    assert text[-1] == "[tool] search_web → 1.00s"
    obj = json.loads(jsonl[-1])
    assert obj["event"] == "tool" and obj["tool"] == "search_web"
    assert obj["ms"] == 1000


def test_json_carries_level_and_logger_for_free(monkeypatch):
    """`level` / `logger` 是 logging 自带的字段，合并后不再需要手工补。"""
    _, jsonl = _capture(monkeypatch)
    L.log_event("probe", "x")

    obj = json.loads(jsonl[-1])
    assert obj["level"] == "INFO"
    assert obj["logger"] == "starforge"


def test_unserializable_payload_falls_back_without_killing_the_request(monkeypatch):
    """序列化不了也不能把请求打挂 —— 退回最小事件（`_JsonFormatter` 兜底）。"""
    _, jsonl = _capture(monkeypatch)

    class _Weird:
        def __repr__(self):
            raise RuntimeError("boom")

    L.log_event("probe", "x", bad=_Weird())

    obj = json.loads(jsonl[-1])
    assert obj["event"] == "probe"


# ── 字段名撞上 LogRecord 内置属性：必须吵，不许静默降级 ─────────────────
# `logging` 对 `extra` 里撞名的键直接抛 KeyError。事后 except 只能退化成
# "只记消息"——整条事件连 event 一起蒸发，不报错、不告警。
# 线上谁随手加了个 `name=`，那条链路所有 tool 事件会集体消失，事后补不回来。

def test_colliding_field_drops_only_that_key(monkeypatch):
    """只丢撞名的那一个键，其余字段照写 —— 别让一条事件整个消失。"""
    _, jsonl = _capture(monkeypatch)
    L.log_event("tool", "[tool] demo", message="撞车", tool="demo", ms=5)

    ev = next(json.loads(x) for x in jsonl
              if json.loads(x).get("event") == "tool")
    assert ev["tool"] == "demo" and ev["ms"] == 5
    assert "message" not in {k for k in ev if ev[k] == "撞车"}


def test_collision_warning_is_itself_an_event(monkeypatch):
    """告警必须带 `event` —— 否则按 event 过滤的下游（包括 bench）根本看不见它。"""
    _, jsonl = _capture(monkeypatch)
    L.log_event("tool", "[tool] demo", name="撞车", tool="demo", ms=5)

    clashes = [json.loads(x) for x in jsonl
               if json.loads(x).get("event") == "log_clash"]
    assert clashes, [json.loads(x) for x in jsonl]
    warn = clashes[-1]
    assert warn["level"] == "WARNING"
    assert "name" in warn["dropped"]
    assert warn["original_event"] == "tool"
    # 其余字段的值要在告警里留底，事后能补回来
    assert warn["tool"] == "demo" and warn["ms"] == 5


def test_colliding_field_does_not_raise_the_event_level(monkeypatch):
    """原事件只是缺了个键，它仍是正常事件 —— 不能跟着告警一起升到 WARNING。

    已经有独立的 `log_clash` 了；再抬一次会让"按 level 告警"的规则误报。
    """
    _, jsonl = _capture(monkeypatch)
    L.log_event("tool", "[tool] demo", name="撞车", tool="demo", ms=5)

    ev = next(json.loads(x) for x in jsonl
              if json.loads(x).get("event") == "tool")
    assert ev["level"] == "INFO", ev


def test_conflict_with_formatter_output_keys_is_loud(monkeypatch):
    """撞上 formatter 自己的输出键（ts/level/logger）也要告警 —— 原来完全无声。

    `_RESERVED` 只列 logging 内部属性时，`ts=` 会被 formatter 的 `key in out`
    悄悄跳过：字段既没写进去、也没有任何告警。
    """
    _, jsonl = _capture(monkeypatch)
    L.log_event("demo3", "正文", ts=123, logger="fake")

    objs = [json.loads(x) for x in jsonl]
    clashes = [o for o in objs if o.get("event") == "log_clash"]
    assert clashes, objs
    assert "ts" in clashes[-1]["dropped"] and "logger" in clashes[-1]["dropped"]
    # 事件本身仍在，formatter 的 ts/logger 也没被顶掉
    ev = next(o for o in objs if o.get("event") == "demo3")
    assert isinstance(ev["ts"], float)
    assert ev["logger"] == "starforge"


def test_formatter_output_keys_are_in_reserved():
    """两类保留名合并在一个集合里，写入前就能拦住。"""
    assert {"ts", "level", "logger", "event", "exc"} <= L._RESERVED


def test_a_string_level_does_not_escape_to_the_caller(monkeypatch):
    """`level` 传成字符串（记忆 L2/L3 那种叫法）不能把异常抛给调用方。

    原来兜底那句 `logger.log(level, text)` 会用同一个坏值二次抛出 ——
    安全网恰好在它该接住的那类输入上是漏的。
    """
    text, jsonl = _capture(monkeypatch)
    L.log_event("x", "正文", level="L2")          # 不能抛

    assert text[-1] == "正文"
    assert json.loads(jsonl[-1])["event"] == "x"


def test_fallback_path_itself_survives_a_rejected_extra(monkeypatch):
    """前置检查漏网 + 坏 level 同时出现时，兜底那行也必须写得出去。

    这是两道防线的**组合**测试：单独测任何一道，另一道都会把它盖住
    （归一化后 level 永远是 int，就走不到 except；只测默认 level 走 extra
    失败时，用回原 level 恰好也是 INFO）。只有两个都失效才暴露 ——
    而这正是调用方会真实撞上的最坏情况。
    """
    text, jsonl = _capture(monkeypatch)
    monkeypatch.setattr(L, "_RESERVED", frozenset())   # 让前置检查失效

    L.log_event("boom", "兜底正文", level="L2", args={"x": 1})   # 不能抛

    objs = [json.loads(x) for x in jsonl]
    assert any(o["level"] == "WARNING" and "boom" in o["message"] for o in objs), objs
    assert text[-1] == "兜底正文"


def test_non_colliding_event_is_unaffected(monkeypatch):
    """正常字段照常写完整，告警逻辑不能误伤。"""
    _, jsonl = _capture(monkeypatch)
    L.log_event("tool", "[tool] fine", tool="demo", ms=7)

    obj = json.loads(jsonl[-1])
    assert obj["event"] == "tool" and obj["tool"] == "demo" and obj["ms"] == 7


def test_collision_check_covers_the_real_logrecord_attributes():
    """`_RESERVED` 必须覆盖 `LogRecord` 上真实存在的全部属性，不能靠人肉维护。"""
    import logging

    real = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)
    missing = real - L._RESERVED
    assert not missing, f"这些内置属性名漏网，撞上会静默降级: {sorted(missing)}"


def test_no_call_site_passes_a_reserved_field_name():
    """AST 扫遍全仓 `log_event(` 的实参名 —— 清单手抄的那种测试守不住新调用点。"""
    import ast
    from pathlib import Path

    # `level`/`msg` 是 log_event 自己的关键字参数，不是业务字段
    own_kwargs = {"level", "msg"}
    src_root = Path(__file__).resolve().parents[2] / "src" / "starforge"
    offenders: list[str] = []
    for path in src_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if name != "log_event":
                continue
            for kw in node.keywords:
                if kw.arg and kw.arg in L._RESERVED and kw.arg not in own_kwargs:
                    offenders.append(f"{path.name}:{node.lineno} {kw.arg}=")
    assert not offenders, offenders


# ── 第三方库的日志也要进同一套输出 ────────────────────────────────────────
# `logging.getLogger("starforge")` 收不到 LangGraph / httpx 的记录；root 空着时
# 它们只经 lastResort 打到 stderr，JSONL 里一条都没有。

def test_third_party_loggers_reach_the_jsonl(tmp_path, monkeypatch):
    """非星火的 logger 发的记录，也要出现在同一份 JSONL 里。"""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(L, "_log_dir", lambda: tmp_path)

    fh = logging.handlers.RotatingFileHandler(tmp_path / "events.jsonl",
                                              encoding="utf-8")
    fh.setFormatter(L._JsonFormatter())
    fh.addFilter(L._ContextFilter())
    root.addHandler(fh)
    root.setLevel(logging.INFO)
    try:
        logging.getLogger("langgraph.checkpoint").warning("第三方库告警")
    finally:
        root.handlers.clear()
        fh.close()

    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines, "第三方库的日志没有落到 JSONL"
    assert "第三方库告警" in lines[-1]


def _fresh_setup():
    """造一个孤立的 logger，跑一遍与 `configure_logging` 相同的装配逻辑。

    不能直接读模块级 `logger.handlers`：别的测试会用 monkeypatch 临时替换它们，
    断言结果取决于执行顺序。
    """
    probe = logging.getLogger("starforge.test_isolation")
    probe.handlers.clear()
    probe.propagate = False
    probe.setLevel(logging.INFO)
    for h in L._build_handlers(logging.Formatter(L._LOG_FORMAT)):
        h.addFilter(L._ContextFilter())
        probe.addHandler(h)
    return probe


def test_no_file_has_two_rotation_handlers(tmp_path, monkeypatch):
    """同一个文件上不能挂两份轮转 handler —— 它们会各自轮转、互相截断。

    只统计我们自己造的 handler：pytest 的 log_file 插件会往 root 挂
    `_FileHandler('\\.\\nul')`、log_capture 会挂 `LogCaptureHandler`，
    那些属于宿主接管，不在本次约束内。
    """
    monkeypatch.setattr(L, "_log_dir", lambda: tmp_path)
    probe = _fresh_setup()
    try:
        files = [h.baseFilename for h in probe.handlers
                 if isinstance(h, logging.FileHandler)]
        dupes = {f for f in files if files.count(f) > 1}
        assert not dupes, f"同一文件挂了多个 handler: {dupes}"
        assert len(files) == 2, files        # .log + .jsonl
    finally:
        for h in probe.handlers:
            h.close()
        probe.handlers.clear()


def test_root_adoption_skips_the_console_handler(tmp_path, monkeypatch):
    """root 只拿文件 handler；控制台那条不重复挂（否则每条日志喷两遍）。"""
    monkeypatch.setattr(L, "_log_dir", lambda: tmp_path)
    handlers = L._build_handlers(logging.Formatter(L._LOG_FORMAT))
    root = logging.getLogger("starforge.test_adopt_console")
    try:
        assert L._adopt_root(handlers, root) is True
        kinds = [type(h).__name__ for h in root.handlers]
        assert kinds == ["RotatingFileHandler", "RotatingFileHandler"], kinds
        assert all(isinstance(h, logging.FileHandler) for h in root.handlers)
    finally:
        root.handlers.clear()
        for h in handlers:
            h.close()


def test_root_adoption_yields_when_the_host_owns_root(tmp_path, monkeypatch):
    """宿主（uvicorn/pytest/用户配置）接管了 root 时必须让位，一个都不加。"""
    monkeypatch.setattr(L, "_log_dir", lambda: tmp_path)
    handlers = L._build_handlers(logging.Formatter(L._LOG_FORMAT))
    host = logging.NullHandler()
    root = logging.getLogger("starforge.test_adopt_busy")
    root.addHandler(host)
    try:
        assert L._adopt_root(handlers, root) is False
        assert root.handlers == [host], "不能往宿主的 root 上再挂"
    finally:
        root.handlers.clear()
        for h in handlers:
            h.close()


def test_root_adoption_lets_warning_through_but_not_info(tmp_path, monkeypatch):
    """验证 level 的**实际效果**，而不是常量关系。

    造一个子 logger 各发一条 INFO 与 WARNING，数 handler 收到几条。只断言
    `root.level == WARNING` 是象征性的：换个写法把 INFO 放过去，那种断言照样绿。

    生效路径（读 CPython 源码确认）：`Logger.isEnabledFor()` → `getEffectiveLevel()`
    沿父链找第一个非零 level，裸 root 的 WARNING 正好是拦住 httpx INFO 的那一级；
    `callHandlers()` 再按各 handler 自己的 level 二次过滤。所以 `_adopt_root`
    绝不能去动 root 或 handler 的 level。
    """
    monkeypatch.setattr(L, "_log_dir", lambda: tmp_path)
    handlers = L._build_handlers(logging.Formatter(L._LOG_FORMAT))

    received: list[int] = []

    class _Counter(logging.Handler):
        def emit(self, record):
            received.append(record.levelno)

    counter = _Counter()
    root = logging.getLogger("starforge.test_effect_root")
    root.setLevel(logging.WARNING)          # 宿主默认；子 logger 继承的就是它
    root.propagate = False
    child = logging.getLogger("starforge.test_effect_root.child")
    child.setLevel(logging.NOTSET)          # 继承 root 的 level
    try:
        L._adopt_root(handlers + [counter], root)
        child.info("httpx 每个请求一行")
        child.warning("langgraph 反序列化告警")
    finally:
        root.handlers.clear()
        for h in handlers:
            h.close()

    assert logging.WARNING in received, "第三方库的 WARNING 被挡住了"
    assert logging.INFO not in received, "第三方库的 INFO 漏进来了（root 被抬到 INFO？）"


def test_adopt_root_reports_failure_when_only_console_is_available():
    """只剩控制台时不能谎报成功 —— 否则启动日志说"已写入"而 root 其实空着。"""
    root = logging.getLogger("starforge.test_adopt_console_only")
    console = logging.StreamHandler()
    assert L._adopt_root([console], root) is False
    assert root.handlers == []
    console.close()


def test_configure_logging_actually_calls_adopt_root(tmp_path, monkeypatch):
    """装配链路必须真的走 `_adopt_root` —— 否则上面三条测的是没人调的函数。"""
    called = []

    def spy(handlers, root):
        called.append(list(handlers))
        return False                      # 不真挂，免得动到 pytest 的 root

    monkeypatch.setattr(L, "_log_dir", lambda: tmp_path)
    monkeypatch.setattr(L, "_adopt_root", spy)
    monkeypatch.setattr(L.logger, "_starforge_configured", False)
    monkeypatch.setattr(L.logger, "handlers", [])
    L.configure_logging()

    assert called, "configure_logging 没有调用 _adopt_root"
    assert called[0], "传进去的 handler 列表不能为空"


# ── 文件必须是**合法 JSONL** ──────────────────────────────────────────────
# 踩过的坑：事件行曾带上 `2026-11-09 16:16:23 [INFO] ` 这样的文本前缀，
# json.loads 逐行全失败，jq / pandas / Loki 一律读不了；我们自己的 bench 靠
# `raw.find("{")` 兜住，反而掩盖了问题。现在两种渲染在同一条记录上分叉，
# 不可能再各自漂移。

def test_the_written_file_is_valid_jsonl(tmp_path, monkeypatch):
    """落盘文件每行都是裸 JSON，`json.loads` 必须逐行成功。"""
    monkeypatch.setattr(L, "_log_dir", lambda: tmp_path)
    probe = logging.getLogger("starforge.test_jsonl_probe")
    probe.handlers.clear()
    probe.propagate = False
    probe.setLevel(logging.INFO)

    text = logging.Formatter(L._LOG_FORMAT)
    fh = logging.handlers.RotatingFileHandler(tmp_path / "events.jsonl",
                                              encoding="utf-8")
    fh.setFormatter(L._JsonFormatter())
    probe.addHandler(fh)
    try:
        probe.info('[tool] x', extra={"event": "tool", "tool": "x", "ms": 5})
        probe.info('[usage] y', extra={"event": "usage", "input": 10})
    finally:
        fh.close()
        probe.handlers.clear()

    raw = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw) == 2, raw
    for line in raw:
        obj = json.loads(line)          # 带前缀的话这里就会抛
        assert obj["event"] in ("tool", "usage"), line
    assert text._fmt == L._LOG_FORMAT


def test_json_handler_is_not_on_the_console():
    """事件是给机器读的；控制台只留人读那一条，别重复喷。"""
    kinds = [type(h).__name__ for h in L.logger.handlers]
    assert kinds.count("StreamHandler") == 1, kinds
    assert kinds.count("RotatingFileHandler") == 2, kinds


def test_text_handler_still_has_its_prefix():
    """文本日志保持人读格式 —— 别为了事件通道把它也改了（bench 正则在读）。"""
    fmt = next(h.formatter for h in L.logger.handlers
               if isinstance(h.formatter, logging.Formatter)
               and not isinstance(h.formatter, L._JsonFormatter))
    assert fmt._fmt == L._LOG_FORMAT, fmt._fmt


# ── 日志目录可隔离（测试不该往生产日志里灌）──────────────────────────────

def test_log_dir_honours_the_override(monkeypatch):
    monkeypatch.setenv("STARFORGE_LOG_DIR", "/custom/logs")
    assert str(L._log_dir()).replace("\\", "/") == "/custom/logs"


def test_log_dir_defaults_to_data_logs(monkeypatch):
    monkeypatch.delenv("STARFORGE_LOG_DIR", raising=False)
    assert L._log_dir().name == "logs"
    assert L._log_dir().parent.name == "data"


def test_test_suite_writes_outside_the_production_log_dir():
    """conftest 必须在 import 前把目录改掉，否则每跑一次测试就污染生产日志。"""
    import os

    path = os.environ.get("STARFORGE_LOG_DIR") or ""
    assert path, "conftest 没有设置 STARFORGE_LOG_DIR，测试日志会写进 data/logs"
    assert "test-logs" in path.replace("\\", "/"), path


# ── 归属靠 contextvars 注入，不靠调用点手写 ───────────────────────────────

def test_filter_injects_bound_context(monkeypatch):
    """入口 `bind_context()` 一次，之后每条记录自动带归属（官方 cookbook 做法）。"""
    _, jsonl = _capture(monkeypatch)
    token = L.bind_context("rid-42", "tid-42")
    try:
        L.log_event("probe", "x")
    finally:
        L.reset_context(token)

    obj = json.loads(jsonl[-1])
    assert obj["request_id"] == "rid-42"
    assert obj["thread_id"] == "tid-42"


def test_explicit_field_beats_the_bound_context(monkeypatch):
    """调用点显式传的值优先 —— 上下文只是兜底，不能覆盖更准确的信息。"""
    _, jsonl = _capture(monkeypatch)
    token = L.bind_context("rid-ctx", "tid-ctx")
    try:
        L.log_event("probe", "x", request_id="rid-explicit")
    finally:
        L.reset_context(token)

    obj = json.loads(jsonl[-1])
    assert obj["request_id"] == "rid-explicit"
    assert obj["thread_id"] == "tid-ctx"


def test_context_does_not_leak_after_reset(monkeypatch):
    """结束必须还原，否则同一进程里下一轮会继承上一轮的归属。"""
    _, jsonl = _capture(monkeypatch)
    token = L.bind_context("rid-old", "tid-old")
    L.reset_context(token)
    L.log_event("probe", "x")

    obj = json.loads(jsonl[-1])
    assert "request_id" not in obj, obj


# ── 追踪开关 ──────────────────────────────────────────────────────────────

def test_tracing_is_off_by_default(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.setattr(L, "_tracing_configured", False)
    monkeypatch.setattr(L, "_TRACING_ACTIVE", False)

    assert L.configure_tracing() is False
    assert L.tracing_active() is False


def test_tracing_needs_an_api_key(monkeypatch):
    """开了开关但没 key 时要明确拒绝，而不是静默半开。"""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setattr(L, "_tracing_configured", False)
    monkeypatch.setattr(L, "_TRACING_ACTIVE", False)

    assert L.configure_tracing() is False


def test_traceable_is_a_noop_when_tracing_is_off(monkeypatch):
    """追踪关着时**完全不包装** —— 业务函数还是原函数，没有多余开销。"""
    monkeypatch.setattr(L, "_TRACING_ACTIVE", False)

    def plain(x):
        return x * 2

    wrapped = L.traceable("x")(plain)
    assert wrapped is not plain            # 外面必须是个转发器
    assert wrapped(21) == 42
    assert L._TRACING_ACTIVE is False


def test_traceable_supports_async_functions(monkeypatch):
    monkeypatch.setattr(L, "_TRACING_ACTIVE", False)

    @L.traceable("x")
    async def work(x):
        return x + 1

    assert asyncio.run(work(41)) == 42


def test_trace_policy_omits_payloads():
    """节点 span 保留、payload 丢掉（记忆块上万字，不该进 trace）。"""
    from langchain.agents.middleware import omit_payload

    policy = L.tracing_policy()
    assert policy.process_inputs is omit_payload
    assert policy.process_outputs is omit_payload


def test_anonymizer_drops_content_but_keeps_shape():
    """脱敏回调只留形状与长度，不留正文。"""
    out = L._anonymize({"messages": ["很长的正文" * 100]})
    assert out == {"messages": ["<str[500]>"]}
    assert "很长的正文" not in json.dumps(out, ensure_ascii=False)


def test_anonymizer_caps_depth():
    """深层结构不能无限展开（否则脱敏本身就成了放大器）。"""
    deep = {"a": {"b": {"c": {"d": "x" * 1000}}}}
    out = L._anonymize(deep)
    assert out["a"]["b"] == "<dict[1]>" or isinstance(out["a"]["b"], str), out
    assert "x" * 100 not in json.dumps(out, ensure_ascii=False)


def test_anonymizer_truncates_long_lists():
    """列表只留前几个，避免把整段历史原样带出去。"""
    out = L._anonymize({"items": [f"第{i}条正文" * 20 for i in range(50)]})
    assert len(out["items"]) == 3, out


def test_anonymizer_keeps_grouping_keys_in_metadata():
    """`thread_id` 这类归属键必须原样保留 —— 抹掉就没法按会话归组了。"""
    out = L._anonymize({
        "thread_id": "bench-07",
        "request_id": "abc123",
        "prompt": "很长的正文" * 100,
    })
    assert out["thread_id"] == "bench-07", out
    assert out["request_id"] == "abc123", out
    # 正文仍然被抹掉
    assert out["prompt"] == "<str[500]>", out



def _silence_sends(monkeypatch):
    """把 SDK 所有外发入口堵死 —— 测试永远不访问外部服务。

    只在类上打桩不够：后台线程拿的是已经构造好的 **实例**，会直接调用
    实例属性上绑定的那个方法对象。所以构造 client 时就把它替换掉。
    """
    import langsmith.client as cl

    dead = lambda self, *a, **k: None  # noqa: E731
    names = ("batch_ingest_runs", "_post_batch_ingest_runs",
             "_flush_run_ops_buffer", "_send_compressed_multipart_req",
             "_send_multipart_req", "_multipart_ingest_ops",
             "_post_ingest_runs", "_create_run_non_batch",
             "_update_run_non_batch")
    for name in names:
        if hasattr(cl.Client, name):
            monkeypatch.setattr(cl.Client, name, dead, raising=False)
    # 把已经存在的模块级 client 实例也换成死方法（后台线程直接调实例属性）
    import langsmith._internal._context as lsctx
    import langsmith.run_trees as rt
    existing = []
    for attr in ("_CLIENT", "_GLOBAL_CLIENT"):
        obj = getattr(lsctx, attr, None)
        if not isinstance(obj, type(None)):
            existing.append(obj)
    if getattr(rt, "_CLIENT", None) is not None:
        existing.append(rt._CLIENT)
    for client in existing:
        for name in names:
            if hasattr(client, name):
                try:
                    monkeypatch.setattr(client, name, dead.__get__(client), raising=False)
                except (AttributeError, TypeError):
                    pass



class _TraceCtx:
    """把 `configure_tracing` 的全局状态与 SDK 客户端位点一起隔离。"""

    def __init__(self, monkeypatch):
        import langsmith._internal._context as lsctx
        import langsmith.run_trees as run_trees

        self.M = __import__("starforge.middleware.logger", fromlist=["x"])
        self.run_trees = run_trees
        self.lsctx = lsctx
        # `_GLOBAL_TRACING_ENABLED` 是模块级全局：fail-closed 会把它置 False，
        # 不还原就会让后面的测试以为追踪整体关着。
        monkeypatch.setattr(lsctx, "_GLOBAL_TRACING_ENABLED", None)
        monkeypatch.setenv("LANGSMITH_TRACING", "true")
        # conftest 为了不让测试外传把 LANGCHAIN_TRACING_V2 钉成 false，
        # 而 SDK 的 tracing_is_enabled() **先读它**、命中了就不再降级到
        # LANGSMITH_TRACING。要测"开启态"必须两处一致。
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
        monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
        # `langsmith.utils.get_env_var` 带 lru_cache：别的测试文件先跑过，
        # 缓存里就留着那时的 "false"，改环境变量也不会失效。清掉再断言。
        try:
            from langsmith.utils import get_env_var

            get_env_var.cache_clear()
        except (ImportError, AttributeError):
            pass
        monkeypatch.setattr(self.M, "_tracing_configured", False)
        monkeypatch.setattr(self.M, "_TRACING_ACTIVE", False)

    def reset(self):
        self.M._TRACING_ACTIVE = False
        self.M._tracing_configured = False
        # `_disable_upstream_tracing()` 会直接写 `os.environ`（真实生产需要），
        # 而 monkeypatch 只管得着自己 set 的那一次。这里手工还原，否则后面
        # 的测试会以为追踪整体关着。
        import os

        os.environ["LANGSMITH_TRACING"] = "false"
        try:
            from langsmith.utils import get_env_var

            get_env_var.cache_clear()      # 别让 false 留在 lru_cache 里
        except (ImportError, AttributeError):
            pass


def test_traceable_redacts_when_running_in_a_separate_task(monkeypatch):
    """在**新 task** 里跑 `@traceable`，拦真正待发送的 payload，确认正文被脱敏。

    为什么必须换 task：`_context._CLIENT` 是 ContextVar，而 `configure_tracing()`
    在 lifespan 那个 task 里 set —— 请求 task 是它的兄弟，拿不到这个值。在同一个
    上下文里断言 `_CLIENT.get()` 等于自证，区分不了"这条入口有用"和"它是摆设"。

    这条同时是**对照实验的另一半**：证明了生产形态下（新 task）脱敏仍然生效。
    """
    import asyncio
    import json

    import langsmith.run_trees as rt_mod
    from langsmith import traceable

    ctx = _TraceCtx(monkeypatch)
    sent: list[dict] = []
    import requests

    monkeypatch.setattr(requests.Session, "request", lambda self, *a, **k: None)
    _silence_sends(monkeypatch)

    # 同步地跑发送那一步，绕开 SDK 的后台线程单例（见对照组测试里的说明）
    def _capture_post(self, exclude_child_runs=True):
        out = self.client._run_transform(self._get_dicts_safe(), copy=False)
        sent.append(dict(out))

    monkeypatch.setattr(rt_mod.RunTree, "post", _capture_post)
    secret = "生产形态下的秘密正文ABC"

    async def _in_new_task():
        @traceable(name="probe_new_task")
        def f(x):
            return secret

        return f({"prompt": secret})

    try:
        assert ctx.M.configure_tracing() is True
        # 关键：在新 task 里跑，模拟请求处理协程
        asyncio.run(_in_new_task())
    finally:
        ctx.reset()

    assert sent, "新 task 里没有产生任何待发送 payload"
    blob = json.dumps(sent, ensure_ascii=False, default=str)
    assert secret not in blob, "新 task（生产形态）下正文原样出现在待发送内容里"
    assert "<str[" in blob, f"看起来脱敏根本没跑：{blob[:200]}"


@pytest.mark.parametrize("entry", ["run_trees", "context", "none"])
def test_which_entry_point_actually_redacts(monkeypatch, entry):
    """对照实验：分别只保留一条入口，看 `@traceable` 的正文是否仍被脱敏。

    实测结论（与读源码一致）：

    - `run_trees._CLIENT`   —— 有效；
    - `_context._CLIENT`    —— 有效（同一上下文内）；
    - `_context._GLOBAL_CLIENT` —— **运行期赋值是空转**：它只在
      `run_trees.py` 的 `_CLIENT = _context._GLOBAL_CLIENT` 被 **import 时读一次**，
      之后没有任何代码再读它。所以这一条不在对照里 —— 单独设它，正文裸传。

    这条测试的意义就是区分"某条入口有用"和"它只是摆设"：只断言
    `_CLIENT.get()` 不是 None 是自证，区分不了。
    """
    import asyncio
    import json

    from langsmith import Client, traceable

    ctx = _TraceCtx(monkeypatch)
    sent: list[dict] = []
    import langsmith.client as cl
    import langsmith.run_trees as rt_mod
    import requests

    monkeypatch.setattr(requests.Session, "request", lambda self, *a, **k: None)
    client = Client(anonymizer=ctx.M._anonymize, api_key="k")

    # 把 RunTree.post() 换成**同步**跑 `_run_transform`：不依赖 SDK 的后台
    # 发送线程（那是模块级单例，别的测试文件已经把它起起来了，换 client 也
    # 不会重建），而且断言的正是脱敏发生的那一步。
    def _capture_post(self, exclude_child_runs=True):
        out = self.client._run_transform(self._get_dicts_safe(), copy=False)
        sent.append(dict(out))

    monkeypatch.setattr(rt_mod.RunTree, "post", _capture_post)

    # 关掉两条有效入口，再按参数只打开一条
    monkeypatch.setattr(ctx.run_trees, "_CLIENT", None)
    monkeypatch.setattr(ctx.lsctx, "_GLOBAL_CLIENT", None)
    ctx.lsctx._CLIENT.set(None)
    if entry == "run_trees":
        ctx.run_trees._CLIENT = client
    elif entry == "context":
        ctx.lsctx._CLIENT.set(client)

    async def go():
        @traceable(name=f"probe_{entry}")
        def f(x):
            return "SECRET"

        f({"prompt": "SECRET"})
        for _ in range(20):
            await asyncio.sleep(0.05)
            if sent:
                break

    try:
        asyncio.run(go())
    finally:
        ctx.reset()

    blob = json.dumps(sent, ensure_ascii=False, default=str)
    assert sent, f"入口={entry} 时没有产生待发送内容"
    if entry == "none":
        assert "SECRET" in blob, "一条入口都没设却仍然脱敏了？对照实验失效"
    else:
        assert "SECRET" not in blob, f"只设 {entry} 时正文裸传: {blob[:120]}"


def test_configure_tracing_fails_closed_when_a_hook_is_missing(monkeypatch):
    """上游改名 / 入口缺失时必须**拒绝开启**，而不是谎报已开启。

    隐私控制失败即放行是最糟的情况：日志写着"正文不外传"，而正文在上传。
    """
    ctx = _TraceCtx(monkeypatch)
    real = ctx.run_trees._CLIENT
    delattr(ctx.run_trees, "_CLIENT")          # 模拟上游改名
    try:
        assert ctx.M.configure_tracing() is False, "入口缺失却报成功"
        assert ctx.M._TRACING_ACTIVE is False
        # 不能凭空造一个没人读的属性
        assert not hasattr(ctx.run_trees, "_CLIENT"), "setattr 凭空造了属性"
    finally:
        ctx.run_trees._CLIENT = real
        ctx.reset()


def test_fail_closed_also_switches_off_the_sdk(monkeypatch):
    """只关我们自己的标志不够 —— LangChain 的 tracer 看的是 SDK 自己的开关。

    关不干净时 SDK 照常建 run，`run_trees._CLIENT` 又是 None，
    `get_cached_client()` 会懒建一个**没挂 anonymizer** 的默认 client，
    正文照样上传，日志却写着"追踪不启用"。
    """
    from langsmith.utils import tracing_is_enabled

    ctx = _TraceCtx(monkeypatch)
    real = ctx.run_trees._CLIENT
    delattr(ctx.run_trees, "_CLIENT")
    try:
        assert ctx.M.configure_tracing() is False
        assert ctx.M.tracing_active() is False
        assert tracing_is_enabled() is False, "SDK 侧仍然认为追踪是开着的"
        assert ctx.lsctx._GLOBAL_TRACING_ENABLED is False
    finally:
        ctx.run_trees._CLIENT = real
        ctx.lsctx._GLOBAL_TRACING_ENABLED = None
        ctx.reset()


def test_anonymizer_self_check_rejects_a_noop_callback(monkeypatch):
    """自检必须看**输出**：挂了一个不做事的回调等于没有脱敏。"""
    from langsmith import Client

    M = __import__("starforge.middleware.logger", fromlist=["x"])
    assert M._anonymizer_attached(Client(anonymizer=M._anonymize, api_key="k"))
    assert not M._anonymizer_attached(Client(api_key="k"))
    assert not M._anonymizer_attached(Client(anonymizer=lambda x: x, api_key="k"))


def test_redaction_survives_the_whole_send_path(monkeypatch):
    """端到端：拦截**脱敏之后**的 payload，确认正文没有出现在上传内容里。

    拦在 `Client.create_run` 入口是错的 —— 那时还没脱敏（脱敏在
    `_run_transform` 里），会误判成"泄露"。这里拦真正要发出的产物。
    """
    import json

    from langsmith import traceable
    from langsmith.run_trees import RunTree

    ctx = _TraceCtx(monkeypatch)
    sent: list[dict] = []
    import langsmith.client as cl

    orig = cl.Client._run_transform

    def spy(self, run, update=False, copy=False):
        out = orig(self, run, update=update, copy=copy)
        if not update:
            sent.append(dict(out))
        return out

    monkeypatch.setattr(cl.Client, "_run_transform", spy)
    # 后台线程持有的是启动时捕获的 client 引用，改类方法对它无效；
    # 堵在最底层的 HTTP 调用上，所有路径都会经过这里。
    import requests
    monkeypatch.setattr(requests.Session, "request",
                        lambda self, *a, **k: None)
    # 测试绝不访问外部服务：把真正发 HTTP 的两条路都断掉（假 key 会被 403，
    # 即使失败也会拖慢测试并留下噪音）。
    # 后台线程持有的是**实例**，打类方法管不住它；把实例上的发送点换掉。
    _silence_sends(monkeypatch)
    secret = "不该上传的秘密正文ABCD"
    try:
        assert ctx.M.configure_tracing() is True

        @traceable(name="probe_traceable")
        def f(x):
            return secret

        f({"prompt": secret})
        rt = RunTree(name="probe_runtree", run_type="chain",
                     inputs={"prompt": secret})
        rt.end()
        rt.post()
    finally:
        ctx.reset()
        # 后台线程可能在 patch 生效前就抓到了 client；等它发完这一轮，
        # 避免把外发的 HTTP 请求漏到下一个测试里。
        import time
        time.sleep(0.2)

    assert sent, "没有捕获到任何将要发送的记录"
    blob = json.dumps(sent, ensure_ascii=False, default=str)
    assert secret not in blob, "正文原样出现在待发送内容里"


# ── 请求归属：专家图里的事件也要挂回本轮 ──────────────────────────────────

def test_ids_fall_back_to_runtime_context():
    """专家图的状态里没有 request_id/thread_id 时，从 runtime.context 补。

    这是实测踩到的：不加回退时，专家的 usage 事件记成 thread=`-`，
    bench 按 thread 归并就永远拿不到专家侧的 token 用量。
    """
    from types import SimpleNamespace

    state = {"messages": []}
    runtime = SimpleNamespace(context=SimpleNamespace(
        request_id="rid-1", thread_id="tid-1"))

    assert L._ids_from(state, runtime) == ("rid-1", "tid-1")
    assert L._ids_from(state, None) == ("", "")


def test_ids_prefer_state_over_context():
    """state 里有值就以 state 为准（总指挥那张图是两条都有的）。"""
    from types import SimpleNamespace

    state = {"request_id": "from-state", "thread_id": "tid-state"}
    runtime = SimpleNamespace(context=SimpleNamespace(
        request_id="from-ctx", thread_id="tid-ctx"))

    assert L._ids_from(state, runtime) == ("from-state", "tid-state")


def test_tool_monitor_emits_a_structured_tool_event(monkeypatch):
    """工具调用要同时产出文本行与结构化事件（含耗时、结果长度、归属）。"""
    text, jsonl = _capture(monkeypatch)

    class _Req:
        tool_call = {"name": "search_web", "args": {"query": "x"}, "id": "c1"}
        state = {"request_id": "rid", "thread_id": "tid"}

    class _Result:
        content = "结果正文"

    class _Handler:
        @staticmethod
        def __call__(_req):
            return _Result()

    L.tool_monitor.wrap_tool_call(_Req(), _Handler())

    events = [json.loads(x) for x in jsonl]
    tool_events = [e for e in events if e.get("event") == "tool"]
    assert tool_events, jsonl
    ev = tool_events[0]
    assert ev["tool"] == "search_web" and ev["ok"] is True
    assert ev["request_id"] == "rid" and ev["thread_id"] == "tid"
    assert ev["chars"] == len("结果正文")
    # 文本渲染仍然是人读那一行
    assert text and "[tool] search_web" in text[-1]


def test_tool_monitor_records_failures(monkeypatch):
    _, jsonl = _capture(monkeypatch)

    class _Req:
        tool_call = {"name": "search_web", "args": {}, "id": "c1"}
        state = {}

    def _boom(_req):
        raise TimeoutError("x")

    with pytest.raises(TimeoutError):
        L.tool_monitor.wrap_tool_call(_Req(), _boom)

    events = [json.loads(x) for x in jsonl]
    ev = next(e for e in events if e.get("event") == "tool")
    assert ev["ok"] is False and ev["error"] == "TimeoutError"
    assert ev["level"] == "ERROR"
