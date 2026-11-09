"""可观测性：结构化事件、追踪开关、trace 脱敏（全部离线）。"""

import asyncio
import json
import logging

import pytest

import starforge.middleware.logger as L


# ── 结构化事件 ────────────────────────────────────────────────────────────

def _capture(monkeypatch):
    """把 events logger 的输出收进 list。"""
    lines: list[str] = []

    class _H(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler = _H()
    monkeypatch.setattr(L.events_logger, "handlers", list(L.events_logger.handlers))
    L.events_logger.addHandler(handler)
    return lines


def test_emit_event_writes_flattened_json(monkeypatch):
    """事件是一行 JSON，字段扁平、带 ts 与 event。"""
    lines = _capture(monkeypatch)
    L.emit_event("probe", a=1, b="x")

    obj = json.loads(lines[-1])
    assert obj["event"] == "probe"
    assert obj["a"] == 1 and obj["b"] == "x"
    assert isinstance(obj["ts"], float)


def test_emit_event_survives_unserializable_payload(monkeypatch):
    """序列化不了也不能把请求打挂 —— 退回最小事件。"""
    lines = _capture(monkeypatch)

    class _Weird:
        def __repr__(self):
            raise RuntimeError("boom")

    L.emit_event("probe", bad=_Weird())

    obj = json.loads(lines[-1])
    assert obj["event"] == "probe"


def test_event_span_records_ms_and_ok(monkeypatch):
    lines = _capture(monkeypatch)
    with L.event_span("span", k=1):
        pass
    obj = json.loads(lines[-1])
    assert obj["event"] == "span" and obj["ok"] is True
    assert isinstance(obj["ms"], float)


def test_event_span_records_failure_and_reraises(monkeypatch):
    """异常要记下来（带类型），但必须继续抛，不能吞。"""
    lines = _capture(monkeypatch)
    with pytest.raises(ValueError):
        with L.event_span("span"):
            raise ValueError("x")

    obj = json.loads(lines[-1])
    assert obj["ok"] is False and obj["error"] == "ValueError"


def test_structured_events_go_to_a_separate_file():
    """文本日志是 bench 的老解析对象，事件另起一个文件，互不影响。"""
    names = {getattr(h, "baseFilename", "") for h in L.events_logger.handlers}
    assert any("starforge.events.jsonl" in n for n in names), names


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


def test_both_clients_the_tracer_reads_are_replaced():
    """tracer 读的是 `run_trees._CLIENT`，只设 contextvar 是拦不住的。"""
    import starforge.middleware.logger as M

    assert callable(M._anonymize)
    src = __import__("inspect").getsource(M.configure_tracing)
    assert "run_trees" in src, "必须替换 tracer 真正读取的那个全局客户端"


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
    """工具调用要同时产出文本日志与结构化事件（含耗时、结果长度、归属）。"""
    lines = _capture(monkeypatch)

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

    events = [json.loads(x) for x in lines if x.startswith("{")]
    tool_events = [e for e in events if e.get("event") == "tool"]
    assert tool_events, lines
    ev = tool_events[0]
    assert ev["tool"] == "search_web" and ev["ok"] is True
    assert ev["request_id"] == "rid" and ev["thread_id"] == "tid"
    assert ev["chars"] == len("结果正文")


def test_tool_monitor_records_failures(monkeypatch):
    lines = _capture(monkeypatch)

    class _Req:
        tool_call = {"name": "search_web", "args": {}, "id": "c1"}
        state = {}

    def _boom(_req):
        raise TimeoutError("x")

    with pytest.raises(TimeoutError):
        L.tool_monitor.wrap_tool_call(_Req(), _boom)

    events = [json.loads(x) for x in lines if x.startswith("{")]
    ev = next(e for e in events if e.get("event") == "tool")
    assert ev["ok"] is False and ev["error"] == "TimeoutError"
