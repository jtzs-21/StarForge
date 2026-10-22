"""回答入口的两道闸：**并发轮数上界**与**整轮墙钟上界**。"""
import asyncio
import time

import httpx
import pytest

import starforge.routers.ask as ask_mod
from starforge.api import app
from starforge.config import settings


@pytest.fixture(autouse=True)
def _reset_gate(monkeypatch):
    """每个用例都把闸门重置。"""
    monkeypatch.setattr(ask_mod, "_ask_gate", None)
    monkeypatch.setattr(ask_mod, "schedule_prune", lambda _: None)
    yield
    ask_mod._ask_gate = None


@pytest.fixture(autouse=True)
def _stub_graph(monkeypatch):
    """流式端点会先取**进程级图单例**（`_get_multiagent`）再交给 `stream_answer`。"""
    sentinel = object()

    async def _fake_get():
        return sentinel

    monkeypatch.setattr(ask_mod, "_get_multiagent", _fake_get)
    return sentinel


def _client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


class _Overlap:
    """记录"同时在跑的假 stream_answer 有几份"，用来证明闸门真的在挡。"""

    def __init__(self):
        self.now = 0
        self.peak = 0

    def enter(self):
        self.now += 1
        self.peak = max(self.peak, self.now)

    def exit(self):
        self.now -= 1


def _fake_stream(overlap=None, *, step=0.0, n=2, first_delay=0.0, hang_after=None):
    """造一个假的 `stream_answer`（异步生成器，形状与真的一致）。"""

    async def _gen(request, thread_id="web-1", graph=None):
        if overlap is not None:
            overlap.enter()
        try:
            if first_delay:
                await asyncio.sleep(first_delay)
            for i in range(n):
                if step:
                    await asyncio.sleep(step)
                yield {"delta": f"块{i}"}
                if hang_after is not None and i + 1 >= hang_after:
                    await asyncio.sleep(30.0)
        finally:
            if overlap is not None:
                overlap.exit()

    return _gen


# ── 图复用（别每条消息重建整张图） ──


def test_stream_passes_the_cached_graph_instead_of_rebuilding(monkeypatch, _stub_graph):
    """**回归闸**：流式端点必须复用进程级图单例，不能让它自己建图。"""
    seen = {}

    async def _fake_stream(request, thread_id="web-1", graph=None):
        seen["graph"] = graph
        yield {"delta": "块0"}

    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream)

    async def _go():
        async with _client() as c:
            return await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "g1"})

    asyncio.run(_go())
    assert seen.get("graph") is _stub_graph, (
        f"流式端点没复用图单例（收到 {seen.get('graph')!r}）—— 会每条消息重建整张图"
    )


# ── 整轮墙钟上界 ──


def test_stream_deadline_aborts_a_hung_turn(monkeypatch):
    """**卡住的一轮必须被中止**，而且中止后还要能吐一条事件给前端收尾。"""
    monkeypatch.setattr(settings, "answer_deadline_seconds", 0.2)
    # 10 秒没有任何事件 = 模型卡死
    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream(first_delay=10.0))

    async def _go():
        t0 = time.monotonic()
        async with _client() as c:
            r = await asyncio.wait_for(
                c.post("/api/ask/stream", json={"request": "你好", "thread_id": "t1"}),
                timeout=2.0,
            )
        return r, time.monotonic() - t0

    r, elapsed = asyncio.run(_go())

    assert "已中止本轮" in r.text, f"超时没有告知前端：{r.text!r}"
    # 证伪点：真让它睡满 10 秒的话这里过不去
    assert elapsed < 5.0, f"闸没生效，等了 {elapsed:.1f}s"


def test_stream_deadline_keeps_what_already_streamed(monkeypatch):
    """半份答案要留着 —— 流出去的正文收不回来，而半份研究比空屏有用。"""
    monkeypatch.setattr(settings, "answer_deadline_seconds", 0.3)
    # 先吐两块，再卡死：模拟"答到一半模型没了"
    monkeypatch.setattr(
        ask_mod, "stream_answer", _fake_stream(step=0.05, n=2, hang_after=2)
    )

    async def _go():
        async with _client() as c:
            return await asyncio.wait_for(
                c.post("/api/ask/stream", json={"request": "你好", "thread_id": "t2"}),
                timeout=2.0,
            )

    r = asyncio.run(_go())
    assert "块0" in r.text, f"已流出的正文被丢了：{r.text!r}"
    assert "已中止本轮" in r.text, f"这轮压根没被中止，断言是空的：{r.text!r}"


def test_stream_normal_turn_is_untouched(monkeypatch):
    """正常一轮：两道闸都不该留下痕迹（没有 error 事件、正文完整）。"""
    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream(n=3))

    async def _go():
        async with _client() as c:
            return await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "t3"})

    r = asyncio.run(_go())
    assert "块0" in r.text and "块2" in r.text
    assert "error" not in r.text, f"正常轮次被闸误伤：{r.text!r}"


def test_non_stream_timeout_is_504(monkeypatch):
    """非流式没有"半截"可言，超时给 504 比 200 带半截答案干净。"""
    monkeypatch.setattr(settings, "answer_deadline_seconds", 0.2)

    class _HungGraph:
        async def ainvoke(self, *a, **kw):
            await asyncio.sleep(10.0)

    async def _fake_get():
        return _HungGraph()

    monkeypatch.setattr(ask_mod, "_get_multiagent", _fake_get)

    async def _go():
        async with _client() as c:
            return await c.post("/api/ask", json={"request": "你好", "thread_id": "t4"})

    r = asyncio.run(_go())
    assert r.status_code == 504, f"期望 504，实际 {r.status_code}: {r.text!r}"


@pytest.mark.parametrize("mode", ["silent", "partial", "continuous"])
def test_deadline_ends_stream_and_releases_resources_after_heartbeats(monkeypatch, mode):
    """超时只发一次错误后结束，保留正文并释放上游、会话锁与并发额度。"""
    monkeypatch.setattr(settings, "answer_deadline_seconds", 0.15)
    monkeypatch.setattr(ask_mod, "_SSE_HEARTBEAT_SECONDS", 0.02)
    closed = []
    pruned = []
    monkeypatch.setattr(ask_mod, "schedule_prune", pruned.append)

    async def source(request, thread_id="web-1", graph=None):
        try:
            if mode != "silent":
                yield {"delta": "已有正文"}
            while True:
                await asyncio.sleep(0.01 if mode == "continuous" else 30)
                yield {"delta": "继续"}
        finally:
            closed.append(thread_id)

    async def connected():
        return False

    monkeypatch.setattr(ask_mod, "stream_answer", source)

    async def run():
        from starforge.schemas.ask import AskRequest
        from types import SimpleNamespace

        response = await ask_mod.ask_stream(
            AskRequest(request="问题", thread_id="deadline-release"),
            SimpleNamespace(is_disconnected=connected),
        )
        frames = []
        iterator = response.body_iterator
        started = time.monotonic()
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(anext(iterator), timeout=1.0)
                except StopAsyncIteration:
                    break
                frames.append(frame)
                assert time.monotonic() - started < 1.0, "超时后仍持续发送心跳"
        finally:
            await iterator.aclose()
        assert time.monotonic() - started < 1.0
        assert "deadline-release" not in ask_mod._thread_locks
        gate = ask_mod._gate()
        for _ in range(settings.max_concurrent_asks):
            await asyncio.wait_for(gate.acquire(), timeout=0.1)
        for _ in range(settings.max_concurrent_asks):
            gate.release()
        return frames

    frames = asyncio.run(run())
    data = b"".join(frames).decode()
    assert data.count("已中止本轮") == 1
    assert "已中止本轮" in frames[-1].decode()
    assert '"done"' not in data
    assert closed == ["deadline-release"]
    assert pruned == ["deadline-release"]
    if mode != "continuous":
        assert b": ping" in b"".join(frames)
    if mode != "silent":
        assert "已有正文" in data


def test_closing_heartbeat_stream_does_not_emit_timeout(monkeypatch):
    """客户端中止立即关闭上游，不等待截止时间也不伪造错误帧。"""
    monkeypatch.setattr(settings, "answer_deadline_seconds", 30.0)
    monkeypatch.setattr(ask_mod, "_SSE_HEARTBEAT_SECONDS", 0.01)
    closed = []

    async def source(request, thread_id="web-1", graph=None):
        try:
            await asyncio.sleep(30)
            yield {"delta": "不该到达"}
        finally:
            closed.append(True)

    async def connected():
        return False

    monkeypatch.setattr(ask_mod, "stream_answer", source)

    async def run():
        from starforge.schemas.ask import AskRequest
        from types import SimpleNamespace

        response = await ask_mod.ask_stream(
            AskRequest(request="问题", thread_id="cancel-release"),
            SimpleNamespace(is_disconnected=connected),
        )
        iterator = response.body_iterator
        assert await asyncio.wait_for(anext(iterator), 1.0) == ask_mod._SSE_HEARTBEAT
        await asyncio.wait_for(iterator.aclose(), 1.0)
        assert "cancel-release" not in ask_mod._thread_locks

    asyncio.run(run())
    assert closed == [True]


# ── 并发轮数上界 ──


def _peak_with_gate(monkeypatch, limit: int) -> int:
    """把闸设成 `limit`，并发发两个请求，返回同时在跑的假 stream 峰值。"""
    monkeypatch.setattr(settings, "max_concurrent_asks", limit)
    overlap = _Overlap()
    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream(overlap, step=0.05, n=4))

    async def _go():
        async with _client() as c:
            await asyncio.gather(
                c.post("/api/ask/stream", json={"request": "甲", "thread_id": "c1"}),
                c.post("/api/ask/stream", json={"request": "乙", "thread_id": "c2"}),
            )

    asyncio.run(_go())
    return overlap.peak


def test_gate_caps_concurrent_asks(monkeypatch):
    """上界为 1 时，两个并发请求必须一个一个来。"""
    assert _peak_with_gate(monkeypatch, 1) == 1


def test_gate_allows_up_to_the_limit(monkeypatch):
    """上界为 2 时两个要能真并行。"""
    assert _peak_with_gate(monkeypatch, 2) == 2


# ── SSE 心跳 ──


def test_heartbeat_fills_a_silent_gap(monkeypatch):
    """空档里要发心跳，否则中间有网关时连接会被判空闲掐断。"""
    monkeypatch.setattr(ask_mod, "_SSE_HEARTBEAT_SECONDS", 0.05)
    # 静默 0.4 秒才出第一个事件 → 按 0.05 的间隔该发好几个心跳
    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream(first_delay=0.4, n=1))

    async def _go():
        async with _client() as c:
            return await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "h1"})

    r = asyncio.run(_go())
    assert ": ping" in r.text, f"空档里一个心跳都没发：{r.text!r}"
    assert "块0" in r.text, f"心跳把正文挤掉了：{r.text!r}"
    # **必须真的是注释帧**，不能是 `data: ": ping"`。
    #
    # 这条断言是补的：原先只查 `": ping" in r.text`，而**旧实现两种写法都能通过** ——
    # 它把心跳也交给 `_sse()` 编码，实际发出去的是 `data: ": ping\n\n"`，前端
    # `JSON.parse` 出来是个**字符串**（合法 JSON！）当帧用，注释语义完全没生效。
    assert 'data: ": ping' not in r.text, (
        f"心跳被包成了 data 帧 —— 前端会把它当帧解析：{r.text!r}"
    )


def test_no_heartbeat_when_events_flow(monkeypatch):
    """事件连续时**不发**心跳 —— 它只填空档，不该在正常流里刷屏。"""
    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream(n=3))

    async def _go():
        async with _client() as c:
            return await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "h2"})

    r = asyncio.run(_go())
    assert ": ping" not in r.text, f"正常流里混进了心跳：{r.text!r}"


def test_stream_response_is_not_cacheable(monkeypatch):
    """逐次生成的回答不该被任何中间层落盘。"""
    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream(n=1))

    async def _go():
        async with _client() as c:
            return await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "h3"})

    cc = asyncio.run(_go()).headers.get("cache-control", "")
    assert "no-store" in cc, f"少了 no-store，中间层可以存下来：{cc!r}"


def test_heartbeat_wrapper_closes_upstream_while_a_wait_is_in_flight():
    """**挂在心跳帧上被关闭**时，收尾必须先收掉在飞的那次 `__anext__` 再关上游。"""
    closed = []

    async def _src():
        try:
            await asyncio.sleep(30.0)   # 一直不产出，逼包装层走到心跳分支
            yield {"delta": 0}
        finally:
            closed.append(True)

    async def _go():
        agen = ask_mod._with_heartbeat(_src(), 0.05)
        frame = await agen.__anext__()
        assert frame == ask_mod._SSE_HEARTBEAT, f"没挂在心跳上，这条测试失去意义: {frame!r}"
        await agen.aclose()            # ← 正是在"有等待在飞"的状态下关闭

    asyncio.run(_go())
    assert closed == [True], "上游没被关掉 —— 取消传不进 graph.astream，本轮不会停下"
