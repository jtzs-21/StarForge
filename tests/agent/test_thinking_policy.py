"""**谁开思考、谁关思考**是一条有依据的策略，不是照默认值 —— 钉住它。

`_build_llm(thinking=True)` 是默认值，但"用默认值"和"权衡后决定开着"是两回事：

- **关**：总指挥（必须，否则 400）、单轮直调那几处（实测省掉整轮一半时间）、
  闲聊助手、两个记忆 agent（后台线程、只做压缩）
- **开**：五个研究型专家 + 安全守门员 —— 它们产出用户真正读的正文，
  思考对质量的贡献**没有量过**，要动得先有一组质量对照

这条策略很容易在重构里被无意改掉（比如有人图省事把某个 `thinking=False` 抄到别处，
或者新加 agent 时忘了它属于哪档）。这个文件就是防这个的。

**手法**：把 `create_agent` 和 `_build_llm` 都换成桩（前者返回入参、后者记录开关），
这样不需要真模型、也不触发任何网络。
"""
import pytest

import starforge.orchestration.agents as A
import starforge.orchestration.multiagent as MA


@pytest.fixture
def recorded(monkeypatch):
    """替换掉真模型与真 create_agent，返回记录用的列表。

    `_build_llm` 在两处各有一份（`agents` 里定义、`multiagent` 里 import 进来的名字），
    所以两处都要 patch —— 只打一处的话，另一路由会去建真模型。
    """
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
    """闲聊关（寒暄一句话，思考没处使）；守门员开（拒绝是合规相关的输出）。

    两者在同一个循环里构建，所以这条测试盯的是"循环里那两个开关别串了"。
    """
    MA._build_workers()
    # 后两条来自 chatbot/safety_guard 那个循环，顺序与源码里的元组一致
    assert recorded[-2:] == [False, True], f"闲聊/守门员的思考开关串了: {recorded[-2:]}"


def test_research_experts_keep_thinking(recorded):
    """五个研究型专家**保持开着** —— 它们产出的是用户真正读的正文。

    要关它们得先有一组质量对照（见 `docs/changes/2026-09-20-多部分并行.md` 的"未做"
    一节），不能顺手改。这条断言在有人那么做时先炸。
    """
    MA._build_workers()
    assert recorded[:5] == [True] * 5, f"研究型专家的思考被悄悄关了: {recorded[:5]}"
