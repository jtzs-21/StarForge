"""回答入口的两道闸：**并发轮数上界**与**整轮墙钟上界**。

这两条都只在出问题时才起作用（单用户正常问一句永远撞不到），所以最容易在重构里
被悄悄删掉而没人发现 —— 这个文件就是让删掉它的人立刻看见红色。

用 ASGITransport 直接打应用，**不跑 lifespan**（它只做启动自检与日志，与本文件无关），
并且把图与 `stream_answer` 全换成假的：这里测的是**路由层那道闸**，不是编排。
"""
import asyncio
import time

import httpx
import pytest

import starforge.routers.ask as ask_mod
from starforge.api import app
from starforge.config import settings


@pytest.fixture(autouse=True)
def _reset_gate(monkeypatch):
    """每个用例都把闸门重置。

    它是模块级懒建的单例，一旦某个用例按自己的 `max_concurrent_asks` 建好了，
    后面的用例会拿到那个旧上界 —— 而 `monkeypatch.setattr(settings, ...)` 是在
    建闸之后才生效的。不重置的话测试之间会互相串。
    """
    monkeypatch.setattr(ask_mod, "_ask_gate", None)
    yield
    ask_mod._ask_gate = None


@pytest.fixture(autouse=True)
def _stub_graph(monkeypatch):
    """流式端点会先取**进程级图单例**（`_get_multiagent`）再交给 `stream_answer`。

    不打桩的话每个用例都会真建一次图（连 Redis、跑 `create_supervisor`，实测 10s+），
    而本文件测的是**路由层那道闸**，不该碰编排层的基础设施。
    """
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
    """造一个假的 `stream_answer`（异步生成器，形状与真的一致）。

    两种"卡住"的样子都要能造，因为它们考的是闸门的不同性质：

    - `first_delay`：**一个事件都没吐就卡住** —— 闸门必须能穿过这段，而不是等下一个
      事件到达才检查（按事件轮询的实现在这里会直接挂死）。
    - `hang_after=k`：**吐了 k 块之后卡住** —— 用来验证中止时已经流出去的那部分还在。
    """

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
    """**回归闸**：流式端点必须复用进程级图单例，不能让它自己建图。

    原先这里不给 `graph`，`stream_answer` 内部就走 `graph or await build_multiagent()`
    —— 于是**每一条流式消息都重建整张图**（含 `create_supervisor` 内部的
    `create_react_agent`，实测约 0.25s/次，且每条消息打印一条 LangGraph v1 弃用警告）。
    更糟的是 `_build_graph()` 会**重新赋值模块级 `_team_graph`** —— 重建即等于把正在
    飞行中的那一轮的总指挥换掉。

    官方明确 `compile()` 是**每个图实例一次**的操作、编译产物跨请求可复用
    （"Never recompile the same graph repeatedly in a loop or request handler"）。
    """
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
    """**卡住的一轮必须被中止**，而且中止后还要能吐一条事件给前端收尾。

    这条盯的是一个具体的不确定点：`asyncio.timeout` 是靠取消任务实现的，而取消
    落在 `yield` 挂起点上时，**后面还能不能再 yield** 需要实测 —— 不能靠推理。
    """
    monkeypatch.setattr(settings, "answer_deadline_seconds", 0.2)
    # 10 秒没有任何事件 = 模型卡死
    monkeypatch.setattr(ask_mod, "stream_answer", _fake_stream(first_delay=10.0))

    async def _go():
        t0 = time.monotonic()
        async with _client() as c:
            r = await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "t1"})
        return r, time.monotonic() - t0

    r, elapsed = asyncio.run(_go())

    assert "已中止本轮" in r.text, f"超时没有告知前端：{r.text!r}"
    # 证伪点：真让它睡满 10 秒的话这里过不去
    assert elapsed < 5.0, f"闸没生效，等了 {elapsed:.1f}s"


def test_stream_deadline_keeps_what_already_streamed(monkeypatch):
    """半份答案要留着 —— 流出去的正文收不回来，而半份研究比空屏有用。

    **必须断言两条**：只查"块0 还在"的话，闸门根本没接上（或压根没超时）时也通过 ——
    那样的断言测不出任何东西。要同时确认"它确实被中止了"，才说明留下的是**被中止那轮**
    已经流出去的那部分。
    """
    monkeypatch.setattr(settings, "answer_deadline_seconds", 0.3)
    # 先吐两块，再卡死：模拟"答到一半模型没了"
    monkeypatch.setattr(
        ask_mod, "stream_answer", _fake_stream(step=0.05, n=2, hang_after=2)
    )

    async def _go():
        async with _client() as c:
            return await c.post("/api/ask/stream", json={"request": "你好", "thread_id": "t2"})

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
    """上界为 2 时两个要能真并行。

    **这条是上一条的证伪对照**：只断言"峰值 == 1"的话，一个被写成串行的实现
    （或者根本没接上、只是我假 stream 自己排队）也会通过。两条一起才说明闸门
    是**按上界**在挡，而不是永远只放一个进去。
    """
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
    """**挂在心跳帧上被关闭**时，收尾必须先收掉在飞的那次 `__anext__` 再关上游。

    这条测试的**状态**是关键，写错状态就等于没测：

    - 挂在**事件帧**上被关闭 → 那次 `__anext__` 已经返回、`pending` 是 None，
      收尾顺序无从体现（第一版就写成了这样，把顺序改反它照样绿）。
    - 挂在**心跳帧**上被关闭 → `pending` 正挂在飞，此时直接 `aclose()` 上游会抛
      "asynchronous generator is already running"，**必须**先 cancel + await。

    所以这里显式断言拿到的是心跳帧 —— 先证明自己在正确的状态里，再验收尾。

    关掉上游这件事本身也有语义：取消要传进 graph.astream，本轮才真的停下。
    """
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
