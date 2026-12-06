"""安全门×记忆加载的并行契约（离线：桩 LLM 与记忆，不联网）。"""

import asyncio
import threading

import starforge.orchestration.multiagent as MA
from starforge.core.structured import GateVerdict

# JEV 第三路离线由根 conftest 统一保证（清空 JEV_API_URL / JEV_API_KEY → classify 恒 None），
# 本文件不再单独桩 —— 单一来源，免得两处口径漂移。


class _FakeLLM:
    """判定恒 safe 的假 LLM（结构化输出直出 verdict）。"""

    def with_structured_output(self, schema, **_kw):
        return self

    async def ainvoke(self, _prompt):
        await asyncio.sleep(0.25)
        return GateVerdict(unsafe=False)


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
        def with_structured_output(self, schema, **_kw):
            return self

        async def ainvoke(self, _prompt):
            gate_started.set()
            # 串行实现（先门后记忆）走到这里时记忆还没开跑 → 1s 超时断言红。
            # 事件由另一线程 set，阻塞本协程最多 1s，正常并行下几乎立即返回。
            assert mem_started.wait(timeout=1.0), \
                "记忆未与安全门同时开跑（退回串行了）"
            return GateVerdict(unsafe=False)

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


def test_memory_failure_preserves_gate_verdict(monkeypatch, caplog):
    """记忆不可用时仍须等待并保留安全门判定。"""
    def boom(state):
        raise RuntimeError("Milvus 连不上")

    monkeypatch.setattr(MA, "load_memory_node", boom)
    for verdict in ({"safety_verdict": "safe"}, {"safety_verdict": "unsafe", "next": "refuse"}):
        async def decide(_state):
            await asyncio.sleep(0.05)
            return verdict

        monkeypatch.setattr(MA, "_gate_verdict", decide)
        out = asyncio.run(MA.safety_gate_node(MA.AgentState(
            request="你好", old_memory="旧记录", memory_text="旧记录", memory_high=True)))
        assert out == {**verdict, "memory_text": "", "old_memory": "", "old_topic": "",
                       "memory_hits": 0, "memory_high": False}
    assert "Milvus" in caplog.text


def test_outer_cancellation_cancels_the_running_children(monkeypatch):
    """**外层被取消**（用户按停止 / 客户端断开 / 图 deadline）时子任务不许变孤儿。"""
    gate_saw_cancel = threading.Event()

    class SleepyLLM:
        def with_structured_output(self, schema, **_kw):
            return self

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
