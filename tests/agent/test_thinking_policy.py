"""**谁开思考、谁关思考**是一条有依据的策略，不是照默认值 —— 钉住它。"""
import pytest

import starforge.orchestration.agents as A
import starforge.orchestration.multiagent as MA


@pytest.fixture
def recorded(monkeypatch):
    """替换掉真模型与真 create_agent，返回记录用的列表。"""
    flags = []
    monkeypatch.setattr(A, "_build_llm", lambda thinking=True: flags.append(thinking) or object())
    monkeypatch.setattr(A, "create_agent", lambda **kw: kw)
    monkeypatch.setattr(MA, "_build_llm", lambda thinking=True: flags.append(thinking) or object())
    monkeypatch.setattr(MA, "create_agent", lambda **kw: kw)
    return flags


def test_memory_agents_disable_thinking(recorded):
    """两个记忆 agent 关思考：只做压缩/合并，而且跑在后台线程里（答案早返回了）。"""
    A.build_memory_creator()
    A.build_memory_updater()
    assert recorded == [False, False], f"记忆 agent 的思考开关被改了: {recorded}"


def test_chatbot_disables_thinking_but_the_guard_does_not(recorded):
    """闲聊关（寒暄一句话，思考没处使）；守门员开（拒绝是合规相关的输出）。"""
    MA._build_workers()
    # 后两条来自 chatbot/safety_guard 那个循环，顺序与源码里的元组一致
    assert recorded[-2:] == [False, True], f"闲聊/守门员的思考开关串了: {recorded[-2:]}"


def test_research_experts_keep_thinking(recorded):
    """五个研究型专家**保持开着** —— 它们产出的是用户真正读的正文。"""
    MA._build_workers()
    assert recorded[:5] == [True] * 5, f"研究型专家的思考被悄悄关了: {recorded[:5]}"
