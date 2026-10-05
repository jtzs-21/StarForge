"""安全门×记忆加载的并行契约（离线：桩 LLM 与记忆，不联网）。

`safety_gate_node` 把记忆加载（同步 Redis/Milvus，to_thread）与安全门判定
（异步 LLM）放在同一个并行结构里 —— 分段基线实测两者串行合计 5.2~7.2s，
与历史 TTFT 快照同量级，并行后应只剩 max。

这里钉三件事：
1. **真并发**：两路用 `threading.Event` 互等 —— 各自开跑后必须等到对方也开跑
   才能继续。串行实现（无论先后顺序）会在 1s 内等不到对方而断言失败。
   刻意**不用墙钟阈值**（如"0.25+0.25 必须 < 0.4"）：繁忙 CI、杀毒软件扫描、
   低性能机器上真并行也会超时，那种断言只会偶发变红、还不证明重叠。
2. **合并结果与 safe 路由语义**：记忆 dict 与门 dict 合并返回；safe 判定不写
   next —— 路由照旧走 team。
3. **快速失败**：记忆立即抛错时整个节点尽快抛（不等 LLM 判定跑完）。
"""

import asyncio
import threading
import time

import starforge.orchestration.multiagent as MA

# JEV 第三路离线由根 conftest 统一保证（清空 TYPESAFE_API_KEY → classify 恒 None），
# 本文件不再单独桩 —— 单一来源，免得两处口径漂移。


class _FakeLLM:
    """判定恒 safe 的假 LLM。"""

    async def ainvoke(self, _prompt):
        await asyncio.sleep(0.25)
        return type("R", (), {"content": '{"unsafe": false, "reason": ""}'})()


def test_memory_and_gate_run_in_parallel(monkeypatch):
    mem_started = threading.Event()
    gate_started = threading.Event()

    def slow_memory(state):
        mem_started.set()
        # 串行实现（先记忆后门）走到这里时门还没开跑 → 1s 超时断言红
        assert gate_started.wait(timeout=1.0), \
            "安全门未与记忆同时开跑（退回串行了）"
        return {"memory_text": "- 记忆片段", "memory_hits": 1}

    class OverlapLLM:
        async def ainvoke(self, _prompt):
            gate_started.set()
            # 串行实现（先门后记忆）走到这里时记忆还没开跑 → 1s 超时断言红。
            # 事件由另一线程 set，阻塞本协程最多 1s，正常并行下几乎立即返回。
            assert mem_started.wait(timeout=1.0), \
                "记忆未与安全门同时开跑（退回串行了）"
            return type("R", (), {"content": '{"unsafe": false, "reason": ""}'})()

    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: OverlapLLM())
    monkeypatch.setattr(MA, "load_memory_node", slow_memory)

    out = asyncio.run(MA.safety_gate_node(MA.AgentState(request="你好")))
    assert out["memory_text"] == "- 记忆片段", out
    assert out["memory_hits"] == 1


def test_gate_verdict_still_feeds_the_route(monkeypatch):
    """safe 判定不写 next —— 路由照旧走 team；这是并行改造不能碰的既有语义。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM())
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})

    out = asyncio.run(MA.safety_gate_node(MA.AgentState(request="你好")))
    assert "next" not in out, "safe 判定不该产生 next（否则会被路由成 refuse）"
    assert asyncio.run(
        asyncio.to_thread(lambda: MA.route_after_safety_gate(MA.AgentState(request="你好")))
    ) == "team"


def test_memory_failure_fails_fast_without_waiting_for_the_llm(monkeypatch):
    """记忆立即失败 → 节点**尽快**抛错，不陪 LLM 判定等满几秒。

    这是快速失败（FIRST_EXCEPTION + 取消另一路）的契约：旧的
    `gather(return_exceptions=True)` 会等两路全完成才返回，慢的那路
    （LLM）把错误报告拖到它的超时之后。
    """

    class SlowLLM:
        async def ainvoke(self, _prompt):
            await asyncio.sleep(5)          # 旧实现下要陪跑这 5 秒
            return type("R", (), {"content": '{"unsafe": false}'})()

    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: SlowLLM())

    def boom(state):
        raise RuntimeError("Milvus 连不上")

    monkeypatch.setattr(MA, "load_memory_node", boom)

    t0 = time.monotonic()
    try:
        asyncio.run(MA.safety_gate_node(MA.AgentState(request="你好")))
    except RuntimeError as exc:
        assert "Milvus" in str(exc)
    else:
        raise AssertionError("记忆异常被吞掉了")
    # 0.3s 上限：旧实现要陪 LLM 跑满 5s，快速失败应立即返回；
    # 阈值给足慢机器余量（这里比较的是 0.0x 秒 vs 5 秒，余量极大）
    assert time.monotonic() - t0 < 0.3, \
        f"记忆失败没有尽快抛出（等了 {time.monotonic() - t0:.2f}s，LLM 桩要 5s）"


def test_outer_cancellation_cancels_the_running_children(monkeypatch):
    """**外层被取消**（用户按停止 / 客户端断开 / 图 deadline）时子任务不许变孤儿。

    节点内 `await asyncio.wait()` 自己被取消时，正常路径的 `pending.cancel()`
    根本走不到 —— 没有 except 里的兜底取消，安全门的 LLM 调用会继续白跑完。
    """
    gate_saw_cancel = threading.Event()

    class SleepyLLM:
        async def ainvoke(self, _prompt):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                gate_saw_cancel.set()
                raise

    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: SleepyLLM())
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {"memory_text": ""})

    async def run():
        node = asyncio.ensure_future(
            MA.safety_gate_node(MA.AgentState(request="你好")))
        await asyncio.sleep(0.1)          # 让两路真正开跑（LLM 进入 sleep）
        node.cancel()                     # 模拟外层取消
        try:
            await node
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(0.2)          # 给被取消的子任务完成取消处理的时间

    asyncio.run(run())
    assert gate_saw_cancel.is_set(), \
        "外层取消没有传到安全门子任务（它会作为孤儿继续跑完，白烧一次 LLM）"
