"""工具成功与异常都应结束同一个浏览器进度项。"""
import asyncio
import importlib
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_tool_progress_start_and_end_share_call_id(monkeypatch, asynchronous, fail):
    monitor_module = importlib.import_module("starforge.middleware.logger")
    events = []
    monkeypatch.setattr(monitor_module, "emit_progress", events.append)
    monkeypatch.setattr(monitor_module, "log_event", lambda *a, **kw: None)
    request = SimpleNamespace(tool_call={"name": "search_web", "id": "call-42", "args": {}})

    def handler(_request):
        if fail:
            raise RuntimeError("private upstream details")
        return SimpleNamespace(content="- 一条资料")

    async def async_handler(_request):
        return handler(_request)

    def invoke():
        if asynchronous:
            return asyncio.run(monitor_module.tool_monitor.awrap_tool_call(request, async_handler))
        return monitor_module.tool_monitor.wrap_tool_call(request, handler)

    if fail:
        with pytest.raises(RuntimeError):
            invoke()
    else:
        invoke()
    assert [event["progress"] for event in events] == ["tool_start", "tool_result"]
    assert all(event["id"] == "call-42" for event in events)
    if fail:
        assert events[-1]["ok"] is False
        assert "private upstream details" not in str(events)
