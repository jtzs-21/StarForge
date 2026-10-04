"""安全门×记忆加载的并行契约（离线：桩 LLM 与记忆，不联网）。

`safety_gate_node` 把记忆加载（同步 Redis/Milvus，to_thread）与安全门判定
（异步 LLM）放在同一个 `asyncio.gather` 里 —— 分段基线实测两者串行合计
5.2~7.2s，与历史 TTFT 快照同量级，并行后应只剩 max。

这里钉两件事：
1. **真并发**：桩各睡 0.25s，串行 ≥0.5s、并行 ~0.25s —— 阈值取 0.4s 能分辨两者
   （只断言"结果对"的话，改回串行测试照样绿，正是要防的假并发测试）。
2. **合并结果与异常优先级**：记忆的 dict 与门的 dict 合并返回；记忆抛异常时
   整个节点抛（保持"记忆先跑，它抛了门根本不会开"的串行语义）。
"""

import asyncio
import time

import starforge.orchestration.multiagent as MA


class _FakeLLM:
    """判定恒 safe 的假 LLM，与真门一样带 0.25s 延迟。"""

    async def ainvoke(self, _prompt):
        await asyncio.sleep(0.25)
        return type("R", (), {"content": '{"unsafe": false, "reason": ""}'})()


def test_memory_and_gate_run_in_parallel(monkeypatch):
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM())

    def slow_memory(state):
        time.sleep(0.25)          # 在 to_thread 里睡，不阻塞事件循环
        return {"memory_text": "- 记忆片段", "memory_hits": 1}

    monkeypatch.setattr(MA, "load_memory_node", slow_memory)

    t0 = time.monotonic()
    out = asyncio.run(MA.safety_gate_node(MA.AgentState(request="你好")))
    elapsed = time.monotonic() - t0

    assert out["memory_text"] == "- 记忆片段", out
    assert out["memory_hits"] == 1
    assert elapsed < 0.4, f"两路没有真并行（串行应 ≥0.5s，实测 {elapsed:.2f}s）"


def test_gate_verdict_still_feeds_the_route(monkeypatch):
    """safe 判定不写 next —— 路由照旧走 team；这是并行改造不能碰的既有语义。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM())
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})

    out = asyncio.run(MA.safety_gate_node(MA.AgentState(request="你好")))
    assert "next" not in out, "safe 判定不该产生 next（否则会被路由成 refuse）"
    assert asyncio.run(
        asyncio.to_thread(lambda: MA.route_after_safety_gate(MA.AgentState(request="你好")))
    ) == "team"


def test_memory_exception_propagates(monkeypatch):
    """记忆抛异常 → 整个节点抛（原先记忆先跑、门根本不会开，语义不变）。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM())

    def boom(state):
        raise RuntimeError("Milvus 连不上")

    monkeypatch.setattr(MA, "load_memory_node", boom)

    try:
        asyncio.run(MA.safety_gate_node(MA.AgentState(request="你好")))
    except RuntimeError as exc:
        assert "Milvus" in str(exc)
    else:
        raise AssertionError("记忆异常被吞掉了")
