"""有界重规划（离线，不调 LLM、不触网）。

设计照 Astro_Agent 的 reflexion（本轮调研）：
- 失败信号先变成**结构化、可执行**的修复项，而不是把一段笼统评语丢回去；
- **没有可执行修法就主动放弃**，不空转到上限（它的 `pipeline_implemented` 准入检查）；
- 计数在 state、判定与自增在**节点体内**，条件边只读决策 token
  —— LangGraph 不会可靠地持久化路由函数里的状态改动。

本项目用它补的是那个老问题：证据门控只会"拦住坏数据"、不会"生成更好的数据"。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.multiagent import (  # noqa: E402
    MAX_REPLAN, AgentState, _replan_instruction, replan_node,
    route_after_evidence_gate, route_after_replan, stream_answer,
)


def _state(**kw):
    base = dict(request="木星大红斑", next="research", evidence_ok=False,
                evidence_reason="未调用任何数据工具")
    base.update(kw)
    return AgentState(**base)


# ── 准入检查：没有可执行的修法就不重试 ────────────────────────────────────

def test_no_instruction_when_evidence_ok():
    assert _replan_instruction(_state(evidence_ok=True)) == ""


def test_no_instruction_for_memory_high():
    """记忆版按定义不搜，重试没意义。"""
    assert _replan_instruction(_state(memory_high=True)) == ""


def test_no_instruction_for_exempt_routes():
    """teach/person/chat 不要求外部依据 —— 不该因为它们没来源就重跑。"""
    for route in ("teach", "person", "chat", "refuse", ""):
        assert _replan_instruction(_state(next=route)) == "", route


def test_instruction_for_gated_routes():
    """三条门控路由都要给出**可执行**的修法（不只是"重做一遍"）。"""
    for route in ("research", "observe", "data"):
        ins = _replan_instruction(_state(next=route))
        assert ins, route
        assert "搜索" in ins or "数据工具" in ins, f"{route} 的修复项不可执行: {ins}"


def test_instruction_gives_a_compliant_exit():
    """修复项里必须给一条**合规的退路**（照 Astro_Agent 的 withheld_sentences）。

    不给退路时，模型只有两个选择：硬着头皮编，或者什么都不说。
    给一句现成的"未获取"句式，它才敢如实说没取到 —— 这是"让它别编"最省事的一招。
    """
    ins = _replan_instruction(_state(next="research"))
    assert "不要编造" in ins, f"修复项没禁止编造: {ins}"
    assert "未能检索到" in ins, f"修复项没给现成的如实说法: {ins}"


# ── 节点：计数与决策都写在体内 ────────────────────────────────────────────

def test_replan_node_increments_and_decides():
    out = replan_node(_state())
    assert out["replan_decision"] == "replan"
    assert out["replan_count"] == 1
    assert out["replan_instruction"]


def test_replan_node_clears_previous_round_evidence():
    """重跑前必须清掉上一版的证据判定与轨迹，否则第二轮门控拿旧值判断。"""
    out = replan_node(_state())
    assert out["evidence_ok"] is True
    assert out["tool_names"] == [] and out["tool_urls"] == []


def test_replan_is_bounded():
    """达到上限后不再重规划 —— 这是"有界"的全部意义（防无限循环）。"""
    out = replan_node(_state(replan_count=MAX_REPLAN))
    assert out["replan_decision"] == "", "超上限仍在重试"


def test_replan_gives_up_when_no_instruction():
    """没有可执行修法时决策为空 —— 主动放弃，不空转。"""
    out = replan_node(_state(next="teach"))
    assert out["replan_decision"] == ""


# ── 路由函数是纯读 ────────────────────────────────────────────────────────

def test_route_after_gate_reads_decision_only():
    assert route_after_evidence_gate(_state(replan_decision="replan")) == "replan"
    # 决策为空时回落到原来的分流逻辑（research 非记忆版 → reviewer）
    assert route_after_evidence_gate(_state()) == "reviewer"


def test_route_after_replan_maps_by_route():
    for route, node in (("research", "researcher"), ("observe", "observer"),
                        ("data", "data_researcher")):
        assert route_after_replan(_state(next=route)) == node


# ── 流式：重跑要丢弃上一版已发出的正文 ────────────────────────────────────

class _Msg:
    def __init__(self, content="", type="AIMessageChunk"):
        self.content = content
        self.type = type
        self.tool_call_chunks = []
        self.tool_calls = []


class _FakeGraph:
    def __init__(self, events):
        self._events = events

    async def astream(self, *a, **kw):
        for e in self._events:
            yield e

    async def aget_state(self, config):
        return type("S", (), {"values": {}})()


def _sub(run_id, content):
    """同一个专家节点、**不同 run 标识**的一条子图消息（标识每次执行都不同）。"""
    return ((f"researcher:{run_id}",), (_Msg(content=content), {}))


def _frames(events):
    out = []
    async def go():
        async for ev in stream_answer("问题", thread_id="t", graph=_FakeGraph(events)):
            out.append(ev)
    asyncio.run(go())
    return out


def test_rerun_emits_reset_before_the_new_version():
    """同节点换了一次执行 = 重跑了 → 先发 reset 让前端丢弃上一版。"""
    frames = _frames([
        _sub("run-1", "第一版半句"),
        _sub("run-2", "第二版正文"),
    ])
    kinds = [next(iter(f.keys())) for f in frames]
    assert "reset" in kinds, f"重跑没有 reset 帧: {frames}"
    assert kinds.index("reset") > kinds.index("delta"), "reset 应在新版正文之前"
    text = "".join(f.get("delta", "") for f in frames)
    assert "第一版" in text and "第二版" in text   # 服务端照发，作废是前端的事


def test_no_reset_within_one_run():
    """同一次执行内的连续 token 不能被判成重跑（否则正文会被反复清空）。"""
    frames = _frames([_sub("run-1", "木星"), _sub("run-1", "大红斑"), _sub("run-1", "是风暴")])
    assert not [f for f in frames if "reset" in f], frames


def test_no_reset_when_first_version_was_empty():
    """上一版一个字都没发出来 → 没什么可丢弃，不发 reset（避免闪一下空白）。"""
    frames = _frames([_sub("run-1", ""), _sub("run-2", "第二版正文")])
    assert not [f for f in frames if "reset" in f], frames
