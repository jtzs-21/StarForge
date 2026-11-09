"""归属与账目：jev 事件要带请求归属，总指挥也要记 token（全部离线）。"""

import asyncio
import json
import logging

import pytest

import starforge.middleware.logger as L
import starforge.orchestration.jev_router as JR
import starforge.orchestration.multiagent as MA


class _Capture:
    """收集 logger 输出的 JSON 渲染（与文本渲染同源同一条记录）。"""

    def __init__(self, monkeypatch):
        self.events: list[dict] = []
        outer = self

        class _H(logging.Handler):
            def __init__(self):
                super().__init__()
                self.setFormatter(L._JsonFormatter())

            def emit(self, record):
                try:
                    outer.events.append(json.loads(self.format(record)))
                except (ValueError, TypeError):
                    pass

        self.handler = _H()
        monkeypatch.setattr(L.logger, "handlers", list(L.logger.handlers))
        L.logger.addHandler(self.handler)

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.events if e.get("event") == kind]


# ── jev 事件必须带归属 ────────────────────────────────────────────────────

def test_jev_event_carries_request_and_thread(monkeypatch):
    """jev 原来两处事件都没传归属，出了问题没法知道是哪一轮触发的。"""
    cap = _Capture(monkeypatch)
    monkeypatch.setattr(JR, "fastpath_mode", lambda: "on")
    monkeypatch.setattr(JR, "endpoint", lambda: ("http://x", "m", 1.0))
    monkeypatch.setattr(JR, "api_key", lambda: "k")
    monkeypatch.setattr(JR, "cache_ttl", lambda: 0.0)

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"answers": {"route": {"choice": "research", "confidence": 0.9},
                                "is_compound": {"noul": 0.1}}}

    class _Client:
        async def post(self, *a, **kw):
            return _Resp()

    monkeypatch.setattr(JR, "_client", lambda: _Client())

    asyncio.run(JR.classify("问题", {"research": "r"},
                            request_id="rid-9", thread_id="tid-9"))

    evs = cap.of("jev")
    assert evs, cap.events
    assert evs[-1]["request_id"] == "rid-9", evs[-1]
    assert evs[-1]["thread_id"] == "tid-9", evs[-1]


def test_jev_cache_hit_still_emits_an_event(monkeypatch):
    """缓存命中也要发事件，否则"这一轮有没有问 JEV"在账上就是空白。"""
    cap = _Capture(monkeypatch)
    monkeypatch.setattr(JR, "fastpath_mode", lambda: "on")
    monkeypatch.setattr(JR, "endpoint", lambda: ("http://x", "m", 1.0))
    monkeypatch.setattr(JR, "api_key", lambda: "k")
    monkeypatch.setattr(JR, "cache_ttl", lambda: 60.0)
    monkeypatch.setattr(JR, "_cache_get",
                        lambda key: JR.JevHint("research", 0.9, False, 0.1, "m"))
    JR.reset_cache()

    asyncio.run(JR.classify("问题", {"research": "r"},
                            request_id="rid-c", thread_id="tid-c"))

    evs = cap.of("jev")
    assert evs and evs[-1].get("cached") is True, cap.events
    assert evs[-1]["request_id"] == "rid-c", evs[-1]


def test_jev_failure_event_also_carries_attribution(monkeypatch):
    cap = _Capture(monkeypatch)
    monkeypatch.setattr(JR, "fastpath_mode", lambda: "on")
    monkeypatch.setattr(JR, "endpoint", lambda: ("http://x", "m", 1.0))
    monkeypatch.setattr(JR, "api_key", lambda: "k")
    monkeypatch.setattr(JR, "cache_ttl", lambda: 0.0)

    class _Client:
        async def post(self, *a, **kw):
            raise TimeoutError("x")

    monkeypatch.setattr(JR, "_client", lambda: _Client())

    asyncio.run(JR.classify("问题", {"research": "r"},
                            request_id="rid-f", thread_id="tid-f"))

    evs = cap.of("jev")
    assert evs and evs[-1]["ok"] is False, cap.events
    assert evs[-1]["request_id"] == "rid-f", evs[-1]


def test_safety_gate_passes_attribution_into_jev():
    """接线核对：`_jev_probe` 必须把本轮的归属传给 classify。"""
    import inspect

    src = inspect.getsource(MA._jev_probe)
    assert "request_id=" in src and "thread_id=" in src, src


# ── 总指挥也要记 token ────────────────────────────────────────────────────

def test_supervisor_chain_includes_usage_log():
    """总指挥是最频繁的一路，不挂 usage_log 的话成本账会明显偏低。"""
    import inspect

    src = inspect.getsource(MA._build_team_graph)
    assert "usage_log" in src, src


def test_every_agent_chain_records_usage():
    """专家链与总指挥链都要有 usage_log —— 缺一路就少一路账。"""
    from starforge.orchestration.agents import _build_middleware

    for enable_search in (True, False):
        names = [type(m).__name__ for m in _build_middleware(enable_search, "x")]
        assert any("usage_log" in n for n in names), names


def test_usage_log_emits_an_event_with_numbers(monkeypatch):
    """usage 事件要带 input/output/cache_read，bench 才统计得出来。"""
    cap = _Capture(monkeypatch)
    msg = type("M", (), {
        "usage_metadata": {"input_tokens": 100, "output_tokens": 20,
                           "input_token_details": {"cache_read": 80}},
        "response_metadata": {},
    })()

    # `@after_model` 装饰后是中间件对象，不是普通函数：调它的钩子本体。
    L.usage_log.after_model({"messages": [msg], "request_id": "r",
                             "thread_id": "t"}, None)

    evs = cap.of("usage")
    assert evs, cap.events
    assert evs[-1]["input"] == 100 and evs[-1]["output"] == 20
    assert evs[-1]["cache_read"] == 80
    assert evs[-1]["request_id"] == "r"
