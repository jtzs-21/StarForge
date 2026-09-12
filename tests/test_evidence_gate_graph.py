"""证据门控在图里的接线（离线，不调 LLM、不碰 Milvus）。

test_evidence.py 验的是判定函数本身；这里验的是**它真的接进图里、并且真的
改变了沉淀行为**。两者缺一不可：函数对但没接线，环路照样转。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402
from starforge.multiagent import (  # noqa: E402
    AgentState, evidence_gate_node, route_after_evidence_gate,
)


# ── 节点本身 ───────────────────────────────────────────────────────────────

def test_gate_node_marks_no_evidence():
    s = AgentState(request="木星大红斑", next="research", tool_names=[], answer="大红斑很大。")
    out = evidence_gate_node(s)
    assert out["evidence_ok"] is False
    assert out["evidence_reason"]


def test_gate_node_passes_when_tool_used():
    s = AgentState(request="木星大红斑", next="research",
                   tool_names=["search_web"], answer="大红斑很大。")
    assert evidence_gate_node(s)["evidence_ok"] is True


def test_gate_node_does_not_call_llm(monkeypatch):
    """门控必须是确定性的 —— 它跑在用户等待回答的关键路径上，多一次 LLM 就多几秒。

    用"禁止一切 LLM 构造"来钉住这条：若哪天有人往门控里加了 LLM，这里会炸。
    """
    import starforge.agents as A

    def boom():
        raise AssertionError("证据门控里不应出现 LLM 调用")

    monkeypatch.setattr(A, "_build_llm", boom)
    s = AgentState(request="x", next="research", tool_names=[], answer="无来源")
    assert evidence_gate_node(s)["evidence_ok"] is False


# ── 路由分支 ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("route,expected", [
    ("research", "reviewer"),
    ("teach", "reviewer"),
    ("person", "reviewer"),
    ("observe", "memory_postprocess"),
    ("data", "memory_postprocess"),
    ("chat", "memory_postprocess"),
])
def test_route_after_gate(route, expected):
    s = AgentState(request="x", next=route, evidence_ok=True)
    assert route_after_evidence_gate(s) == expected


def test_memory_high_skips_reviewer_for_research():
    """记忆版回答跳过评审（保持改动前的行为）——review 要求真实来源，会打回超时。"""
    s = AgentState(request="x", next="research", memory_high=True)
    assert route_after_evidence_gate(s) == "memory_postprocess"


# ── 图接线 ─────────────────────────────────────────────────────────────────

def test_all_experts_pass_through_gate():
    """六个专家节点都必须先过门控 —— 漏一个就等于给那条路由留了后门。"""
    from starforge.multiagent import _build_graph

    g = _build_graph()
    edges = set(g.edges)
    for node in ("researcher", "science_teacher", "celebrity",
                 "observer", "data_researcher", "chatbot"):
        assert (node, "evidence_gate") in edges, f"{node} 未接门控"


def test_refuse_still_ends_directly():
    """拒绝路径不沉淀记忆，也不该过门控（它没有事实主张）。"""
    from starforge.multiagent import _build_graph

    edges = set(_build_graph().edges)
    assert ("refuse", "__end__") in edges
    assert not any(s == "refuse" and t == "evidence_gate" for s, t in edges)


# ── 沉淀拦截（这条是环路的断点） ───────────────────────────────────────────

def test_no_evidence_forces_skip_save_type(monkeypatch):
    """门控判否时，memory_postprocess 必须把 save_type 改写成 skip。

    断的就是这一环：无来源回答→落库→下次命中记忆→走禁搜索 agent→又无来源。
    若这里不拦，后面的 extract + save_research 会照常执行，环继续转。
    """
    import json

    import starforge.multiagent as MA

    class _FakeLLM:
        def invoke(self, *a, **kw):
            return type("R", (), {"content": json.dumps(
                {"save_type": "new", "topic": "木星大红斑",
                 "profiles": [{"key": "家乡", "value": "武汉"}]}, ensure_ascii=False)})()

    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM())

    s = AgentState(request="我在武汉，木星大红斑是什么", next="research",
                   answer="大红斑很大。", evidence_ok=False,
                   evidence_reason="未调用任何数据工具")
    out = MA.memory_postprocess_node(s)
    assert out["save_type"] == "skip", "无证据却仍要沉淀"
    # 画像照常提取 —— 它来自用户本人的话，与回答有没有来源无关
    assert out["profiles"] == [{"key": "家乡", "value": "武汉"}]
    assert out["topic"] == "木星大红斑"


def test_with_evidence_save_type_is_untouched(monkeypatch):
    """有证据时不得改写 —— 否则门控会变成"什么都不记"。"""
    import json

    import starforge.multiagent as MA

    class _FakeLLM:
        def invoke(self, *a, **kw):
            return type("R", (), {"content": json.dumps(
                {"save_type": "new", "topic": "木星大红斑", "profiles": []})})()

    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM())
    s = AgentState(request="木星大红斑", next="research", answer="有来源的报告",
                   evidence_ok=True)
    assert MA.memory_postprocess_node(s)["save_type"] == "new"


def test_memory_high_still_skips_save(monkeypatch):
    """记忆版回答照旧不重复沉淀（这条原行为不能被门控搅乱）。"""
    import starforge.multiagent as MA

    monkeypatch.setattr(MA, "_build_llm", lambda: pytest.fail("记忆版不该调 LLM"))
    s = AgentState(request="x", next="research", memory_high=True, answer="来自记忆")
    assert MA.memory_postprocess_node(s)["save_type"] == "skip"
