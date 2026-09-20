"""多部分请求（总指挥派多个专家）的接线、还原与合成。全部离线，不调 LLM。

这一版的总指挥是 langgraph-supervisor 的 `create_supervisor`：**没有事先的计划**，
每一步由它看完全部已有产出后再决定下一个交给谁。所以这里要测的不再是"规划解析"，
而是**从消息流里还原事实**这件事 —— 还原错了不会报错，只会让答案少一半，
或把"已交接给 supervisor"这句系统话当成专家报告拼进最终答案。
"""

import asyncio
import time

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

import starforge.orchestration.multiagent as MA

_HANDOFF = {"__handoff_destination": "researcher"}
_HANDOFF_BACK = {"__is_handoff_back": True}


def _sup(text, tool=None, cid="c0"):
    """总指挥的一条消息（正文 = 它给下一个专家的任务）。"""
    calls = [{"name": tool, "args": {}, "id": cid}] if tool else []
    return AIMessage(content=text, tool_calls=calls)


def _handoff(worker="researcher", cid="c0", task=""):
    """交接工具的回执 —— 唯一能证明"控制权真的交给了 worker"的消息，任务也挂在它上面。"""
    return ToolMessage(content=f"Successfully transferred to {worker}", name=f"transfer_to_{worker}",
                       tool_call_id=cid, artifact={"task": task},
                       response_metadata={"__handoff_destination": worker})


def _handoff_back(worker):
    """库自动加的"交回总指挥"回执对。**正文是系统话，不是专家报告。**"""
    return AIMessage(content=f"Transferring back to supervisor", name=worker,
                     response_metadata=_HANDOFF_BACK)


def _handoff_back_tool(worker):
    return ToolMessage(content="Successfully transferred back to supervisor",
                       name="transfer_back_to_supervisor", tool_call_id="b1",
                       response_metadata=_HANDOFF_BACK)


def _worker(worker, text):
    return AIMessage(content=text, name=worker)


# ── 交接轨迹还原 ──────────────────────────────────────────────────────────

def test_transcript_pairs_task_with_answer_in_order():
    """轨迹必须**顺序扫一遍**：任务挂在交接回执上，产出在交接**之后**。
    分开过滤就配不上对 —— 两个部分的答案会互换，而答案看起来完全正常。"""
    msgs = [
        AIMessage(content="用户问题"),
        _sup("", "transfer_to_researcher", "c1"), _handoff("researcher", "c1", "研究木星大红斑。"),
        _worker("researcher", "研究报告正文"),
        _handoff_back("researcher"), _handoff_back_tool("researcher"),
        _sup("", "transfer_to_observer", "c2"), _handoff("observer", "c2", "今晚在北京几点看木星。"),
        _worker("observer", "观星计划正文"),
        _handoff_back("observer"), _handoff_back_tool("observer"),
        _sup("已完成。"),
    ]
    out = MA._read_transcript(msgs)
    assert [r["worker"] for r in out] == ["researcher", "observer"], out
    assert [r["task"] for r in out] == ["研究木星大红斑。", "今晚在北京几点看木星。"], out
    assert [r["answer"] for r in out] == ["研究报告正文", "观星计划正文"], out


def test_transcript_does_not_take_the_task_from_supervisor_prose():
    """任务**只**认交接工具的参数，不认总指挥消息的正文。

    曾经从正文里取任务，结果实测时总指挥在正文里只写了一句"我会按顺序处理这两个部分"，
    两个专家各收到同一句废话、双双答不出来，而整条链路**不报任何错**。任务改成工具参数
    之后，正文里那些过渡话完全不该被当成任务。
    """
    msgs = [
        _sup("我会按顺序处理这两个部分。", "transfer_to_researcher", "c1"),
        _handoff("researcher", "c1", task="研究木星大红斑的最新进展。"),
    ]
    out = MA._read_transcript(msgs)
    assert out[0]["task"] == "研究木星大红斑的最新进展。", out

    # 回执上没带任务（比如模型用了库自带的交接工具）→ 认成空，由调用方回落原始请求，
    # 而不是把总指挥的过渡话当任务
    out2 = MA._read_transcript([_sup("我会按顺序处理。", "transfer_to_researcher", "c1"),
                                _handoff("researcher", "c1")])
    assert out2[0]["task"] == "", out2


def test_transcript_skips_handoff_back_messages():
    """交接回执与专家产出**同名**（都是 `name=<worker>`），只能靠 `__is_handoff_back` 区分。

    不跳过的后果：回执正文 "Transferring back to supervisor" 被当成专家报告，
    合成时混进最终答案，且它没有任何内容 —— 用户看到一句系统话。
    """
    msgs = [
        _sup("任务", "transfer_to_researcher", "c1"), _handoff("researcher", "c1"),
        _handoff_back("researcher"), _handoff_back_tool("researcher"),
        _worker("researcher", "真正的报告"),
    ]
    out = MA._read_transcript(msgs)
    assert len(out) == 1, out
    assert out[0]["answer"] == "真正的报告", out


def test_transcript_ignores_supervisor_closing_without_new_handoff():
    """总指挥的收尾消息没有 name，**不能**生成一条新记录。"""
    msgs = [
        _sup("", "transfer_to_researcher", "c1"), _handoff("researcher", "c1", "任务"),
        _worker("researcher", "报告"),
        _sup("以上就是全部内容。"),
    ]
    out = MA._read_transcript(msgs)
    assert len(out) == 1 and out[0]["task"] == "任务", out


def test_transcript_is_empty_when_nothing_was_handed_off():
    """总指挥一个专家都没派（它直接回答了）→ 空轨迹，由 team_node 回落 chat。"""
    assert MA._read_transcript([AIMessage(content="你好呀")]) == []


def test_worker_task_is_the_message_just_before_the_handoff():
    """第二个 worker 拿到的必须是**它自己**的任务，不是第一个那份、也不是交接回执里的
    那句 "Transferring back to supervisor"。"""
    msgs = [
        _sup("", "transfer_to_researcher", "c1"), _handoff("researcher", "c1", "第一个任务"),
        _worker("researcher", "第一份报告"),
        _handoff_back("researcher"), _handoff_back_tool("researcher"),
        _sup("", "transfer_to_observer", "c2"), _handoff("observer", "c2", "第二个任务"),
    ]
    out = MA._read_transcript(msgs)
    assert out[-1] == {"worker": "observer", "task": "第二个任务", "answer": ""}, out


def test_handoff_tool_carries_the_task_as_a_required_argument():
    """交接工具的 `task` 必须是**必填参数**（schema 层强制）。

    这是这次改动的全部意义：靠提示词要求模型"把任务写进消息正文"实测不可靠 ——
    它会写"我会按顺序处理这两部分"。做成必填参数之后，模型要么填，要么调不出这个工具。
    """
    names = {t for t in MA._handoff_tool("researcher", "研究员").args}
    assert "task" in names, names
    # 注入的两个参数不该出现在模型看到的 schema 里
    assert not names & {"state", "tool_call_id"}, names
    args = MA._handoff_tool("researcher", "研究员").args
    assert "task" in args and args["task"].get("type") == "string", args


def test_handoff_tool_survives_other_tool_calls_in_the_same_turn():
    """模型在同一轮里除了交接还调了别的工具时，消息历史必须仍然合法。

    不处理的话那条助手消息里剩下的 tool_call 没有对应的 ToolMessage，LangGraph 下一步
    直接抛 INVALID_CHAT_HISTORY，**整轮中断**（实测 v2-compound-11 就是这么挂的）。

    为什么不能指望 API 挡住：`parallel_tool_calls=False` 官方文档写明**只对 OpenAI /
    Anthropic 生效**，DeepSeek 照发多个 tool_call。所以只能在工具里自己兜。
    """
    t = MA._handoff_tool("researcher", "研究")
    last = AIMessage(content="先声明再交接", tool_calls=[
        {"name": "declare_parts", "args": {"count": 2}, "id": "other"},
        {"name": "transfer_to_researcher", "args": {"task": "查木星"}, "id": "mine"},
    ])
    cmd = t.func(task="查木星", state={"messages": [AIMessage(content="用户问题"), last]},
                 tool_call_id="mine")
    msgs = cmd.update["messages"]
    # 最后两条必须是"只含交接这一个 call"的助手消息 + 它的回执
    tail_ai, tail_tool = msgs[-2], msgs[-1]
    assert [tc["id"] for tc in tail_ai.tool_calls] == ["mine"], tail_ai.tool_calls
    assert tail_tool.tool_call_id == "mine", tail_tool
    assert not [tc for m in msgs for tc in (getattr(m, "tool_calls", None) or [])
                if tc["id"] == "other"], "被摘掉的 tool_call 又留在了历史里"
    # 除最后两条外，历史原样保留
    assert msgs[0].content == "用户问题", msgs


def test_handoff_tool_keeps_the_plain_path_when_it_is_the_only_call():
    """正常情况（一轮只有一个交接）不许改动历史 —— 多加节点会污染上下文。"""
    t = MA._handoff_tool("researcher", "研究")
    last = AIMessage(content="交出去", tool_calls=[
        {"name": "transfer_to_researcher", "args": {"task": "查木星"}, "id": "mine"}])
    cmd = t.func(task="查木星", state={"messages": [AIMessage(content="用户问题"), last]},
                 tool_call_id="mine")
    msgs = cmd.update["messages"]
    assert len(msgs) == 3, msgs                       # 原两条 + 回执，没有额外重写
    assert msgs[1] is last, "唯一的交接调用不该被重写成新对象"
    assert cmd.update["task"] == "查木星"              # 任务走状态通道，worker 直接读


def test_every_worker_has_a_handoff_tool_with_its_destination_marked():
    """库要求**给全**定制交接工具（漏一个会在构图时抛）。
    目标名写在 metadata 里 —— 库就是靠它认出"这是个交接工具"并替换掉自带那套的。"""
    for name in MA._TEAM_WORKERS:
        t = MA._handoff_tool(name, MA._TEAM_EXPERTS[name])
        assert t.name == f"transfer_to_{name}", t.name
        assert t.metadata == {"__handoff_destination": name}, t.metadata


def test_routing_criteria_live_in_the_tool_descriptions():
    """路由判据必须写在**工具描述**里，且每个专家一条、不能漏。

    tool-calling 模式下模型是照着工具描述挑工具的。判据只写在系统提示词中段的话，
    模型选工具时未必回头看那一段 —— 实测 `researcher` 与 `science_teacher` 的边界题
    会漂（'某个天体到底是什么' 被派去讲故事）。这条锁住判据的位置，防止有人为了
    "提示词更好读"把它挪回系统提示词里。
    """
    assert set(MA._TEAM_EXPERTS) == set(MA._TEAM_WORKERS), "每个 worker 都要有一条判据"
    for name, desc in MA._TEAM_EXPERTS.items():
        t = MA._handoff_tool(name, desc)
        assert desc in t.description, (name, t.description[:80])
        # 每条判据都要交代"什么时候用它"，光有名称不算判据
        assert len(desc) > 40, (name, desc)
    # 最容易混的那对必须**互相点名**，否则模型只能靠猜
    assert "transfer_to_science_teacher" in MA._TEAM_EXPERTS["researcher"]
    assert "transfer_to_researcher" in MA._TEAM_EXPERTS["science_teacher"]
    # 科普那条必须把"点名了人物"的出口指给 celebrity，否则人物题会被讲成故事
    assert "transfer_to_celebrity" in MA._TEAM_EXPERTS["science_teacher"]


# ── declare_parts：流式层唯一的判据 ────────────────────────────────────────

def _declared(n):
    return ToolMessage(content=f"已声明共 {n} 个部分：甲、乙", name="declare_parts",
                       tool_call_id="d1")


def test_declared_parts_defaults_to_one():
    """没声明 → 1（**不压制**）。

    这个默认值的方向不能反：流式层按它决定压不压制专家正文，而正文一旦流出去就收不回。
    误判成 1 只是多流一段半成品（看得见、无害）；误判成多部分会让用户对着空白等。
    """
    assert MA.declared_parts([]) == 1
    assert MA.declared_parts([AIMessage(content="随便说点什么")]) == 1


def test_declared_parts_reads_the_tool_receipt():
    assert MA.declared_parts([_declared(2)]) == 2


def test_declared_parts_takes_the_latest_declaration():
    """模型可能声明两次（第二次改口）—— 取最后一次。"""
    assert MA.declared_parts([_declared(2), _declared(3)]) == 3


def _declare(parts):
    """直接调工具函数，绕过注入参数（与交接工具那几条测试同一个手法）。"""
    return MA.declare_parts.func(parts=parts, state={"messages": [AIMessage(content="用户问题")]},
                                 tool_call_id="d1")


def test_declare_parts_clamps_to_max_subtasks():
    """模型幻觉出十几个部分时夹到上限：这个数是流式层压不压制的开关，越界会让它抖。"""
    plan = [{"worker": "researcher", "task": f"任务{i}"} for i in range(9)]
    cmd = _declare(plan)
    assert len(cmd.update["plan"]) == MA.MAX_SUBTASKS, cmd.update["plan"]
    assert MA.declared_parts([_declared(99)]) == MA.MAX_SUBTASKS


def test_declare_parts_ends_the_team_graph_with_the_plan():
    """填出合法计划 → 工具返回 `Command(goto=END)`，把计划与回执一起交出去。

    这是并行的**发车信号**：那张图必须当场结束（否则总指挥会接着逐个交接，又变回串行），
    而计划必须落在状态里（`team_node` 从那儿取）。
    """
    cmd = _declare([{"worker": "researcher", "task": "查木星"},
                    {"worker": "observer", "task": "看木星"}])
    assert cmd.goto is MA.END, cmd.goto
    assert [p["worker"] for p in cmd.update["plan"]] == ["researcher", "observer"]
    # 回执正文必须保持 `共 N 个部分`：declared_parts 靠它解析，而流式层靠它决定压不压制
    receipt = cmd.update["messages"][-1]
    assert receipt.name == "declare_parts", receipt.name
    assert MA.declared_parts([receipt]) == 2, receipt.content


def test_declare_parts_falls_back_instead_of_erroring_on_a_bad_plan():
    """计划填坏（专家名不认识、凑不满 2 个）→ **不给计划，回落成逐个交接**，不报错。

    报错会让总指挥整轮卡住；而"这次没并起来"只是慢一点，用户拿到的答案不变。
    这是兜底方向的选择，与 `safety_gate` 的"解析失败按 safe 放行"同向。
    """
    assert isinstance(_declare([{"worker": "不存在", "task": "x"}]), str)
    assert isinstance(_declare([{"worker": "researcher", "task": ""}]), str)
    assert isinstance(_declare([{"worker": "researcher", "task": "只有一个"}]),
                      str), "只有一个合法部分时不该发车"
    # 三个里坏一个 → 剩两个仍能发车
    cmd = _declare([{"worker": "researcher", "task": "甲"},
                    {"worker": "不存在", "task": "乙"},
                    {"worker": "observer", "task": "丙"}])
    assert [p["worker"] for p in cmd.update["plan"]] == ["researcher", "observer"]


# ── 合成 ──────────────────────────────────────────────────────────────────

class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    def invoke(self, _prompt):
        return type("R", (), {"content": self.payload})()

    async def ainvoke(self, _prompt):
        # 节点现在是 async、走 ainvoke（主图统一成异步之后）
        return self.invoke(_prompt)


def _synth_state(**kw):
    return MA.AgentState(
        request="研究木星大红斑，然后今晚在北京看木星",
        next="research",
        subtasks=[{"route": "research", "worker": "researcher", "request": "研究"},
                  {"route": "observe", "worker": "observer", "request": "观测"}],
        subtask_answers=[
            "研究报告正文。\n\n## 📚 来源\n- https://nasa.gov/a",
            "观测计划正文。\n\n## 📚 来源\n- https://b.com/b",
        ], **kw)


def test_compose_merges_sources_even_if_the_llm_drops_them(monkeypatch):
    """来源清单由**代码**合并，不交给模型。

    主编排漏抄一节时，记忆沉淀的出处（topic_sources 是从 answer 里抓 URL 的）和评测的
    must_have_sources 会一起静默失败 —— 而"少写了一节"看起来完全正常，没人会发现。
    """
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM("合成后的一份答案，没写来源小节。"))
    out = asyncio.run(MA.compose_node(_synth_state()))
    assert "https://nasa.gov/a" in out["answer"]
    assert "https://b.com/b" in out["answer"]
    assert out["answer"].count("📚 来源") == 1, out["answer"]


def test_compose_falls_back_to_concatenation_on_empty_output(monkeypatch):
    """合成输出为空 → 退回直接拼接：分开看着乱，但内容全在。
    返回空串会让用户对着一个空白气泡，还往记忆里沉淀一条空记录。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM("   "))
    out = asyncio.run(MA.compose_node(_synth_state()))
    assert "研究报告正文" in out["answer"] and "观测计划正文" in out["answer"]


def test_compose_appends_no_sources_section_when_there_are_none(monkeypatch):
    """两部分都没有 URL 时不该冒出一个空标题。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM("合成答案。"))
    s = MA.AgentState(request="x", subtasks=_synth_state().subtasks,
                      subtask_answers=["甲", "乙"])
    assert "📚 来源" not in asyncio.run(MA.compose_node(s))["answer"]


def test_compose_single_part_is_verbatim_and_calls_no_llm(monkeypatch):
    """单部分：**逐字**用专家原文，且**一次 LLM 都不调**。

    改写会同时踩两件事：用户已经在流式里逐字看过这份正文了（改写后"看到的"和"存下的"
    对不上），以及评测锁在原文上的 H1 结构、来源小节、must_contain 特征词。
    """
    def _boom(*a, **kw):
        raise AssertionError("单部分路径不该调 LLM")
    monkeypatch.setattr(MA, "_build_llm", _boom)
    s = MA.AgentState(request="木星大红斑是什么", next="research",
                      subtasks=[{"route": "research", "worker": "researcher", "request": "x"}],
                      subtask_answers=["研究员报告正文\n\n## 📚 来源\n- https://nasa.gov/a"])
    out = asyncio.run(MA.compose_node(s))
    assert out["answer"] == "研究员报告正文\n\n## 📚 来源\n- https://nasa.gov/a", out["answer"]


def test_compose_writes_the_conversation_once(monkeypatch):
    """conversation 由 compose **统一**补（这是它唯一的写入点）。

    专家节点在团队里跑，`_make_worker` 会丢掉它们写的 conversation —— 不丢的话
    `_history_text` 会把前一份长报告当成"上一轮对话"喂给下一个专家，
    观测专家看到"木星已经研究过了"可能直接跳过 observe_sky（评测那关必挂）。
    """
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM("合成"))
    out = asyncio.run(MA.compose_node(_synth_state()))
    assert len(out["conversation"]) == 2, out["conversation"]
    assert out["conversation"][0] == "用户：研究木星大红斑，然后今晚在北京看木星"
    # 存的必须与展示的**同一份文本**（含末尾补的来源小节），否则记忆里的出处对不上
    assert out["conversation"][1] == "助手：" + out["answer"], out["conversation"]


def test_single_part_expert_gets_the_original_request_not_the_rewrite(monkeypatch):
    """单部分时专家拿**原始请求**，不是总指挥改写的那版。

    旧版就是逐字传原句；改写会改变专家的工具行为（实测 v2-research-05 因为拿到改写版
    任务而多调了一次日历工具）。单意图零回归是硬约束。
    多部分才用改写版 —— 不拆开就没法让每个专家各自作答。
    """
    seen: list = []
    script = [
        AIMessage(content="好的。", tool_calls=[_tc("transfer_to_researcher", "c1",
                                                   task="改写过的任务文本")]),
        AIMessage(content="已完成。"),
    ]
    go = _install(monkeypatch, script, {"researcher": "正文"})
    # 把假 worker 换成记账版：记下它拿到的团队状态
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _fake_worker("researcher", "正文", seen))
    asyncio.run(go("用户的原话", "orig-req"))
    assert [MA._task_text(st) for st in seen] == ["用户的原话"], seen


def test_multi_part_expert_gets_the_rewritten_task(monkeypatch):
    """多部分时专家拿**改写后的子任务** —— 不拆开，每个专家都会把整个复合问题重答一遍。"""
    seen: list = []

    go = _install(monkeypatch, _multi_script(), {"researcher": "甲", "observer": "乙"})
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _fake_worker("researcher", "甲", seen))
    asyncio.run(go("用户的原话", "rewritten-task"))
    assert [MA._task_text(st) for st in seen] == ["研究木星大红斑的最新进展。"], seen


def test_workers_do_not_leak_conversation_into_previous_reports():
    """专家的产出不会经 conversation 回流到下一个专家的系统提示词里。"""
    st = MA.AgentState(request="任务", conversation=["用户：之前的问题", "助手：之前的回答"])
    assert MA._history_text(st).count("之前的回答") == 1


# ── 端到端（离线）：总指挥真的把两个专家都派出去了 ────────────────────────
# 单元测试锁得住每个零件，锁不住**接线**：worker 包的图、状态通道、交接工具的
# 目标名三者之一写错时，单部分那条路完全不受影响，只有真跑一遍多部分才看得见。

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult

# 认总指挥的提示词用一句**只有它有**的话，不能只用开头的身份 —— `_SYNTHESIS_SYSTEM`
# 也是"你是 StarForge 总指挥…"开头的，用身份当判据会让合成调用被当成总指挥调用，
# 于是合成拿到总指挥剧本里的下一句话（症状：最终答案是"已完成。"）。
_SUP_MARK = "你决定把它交给哪位专家做"


class _ScriptedChat(BaseChatModel):
    """按提示词分派的假 chat 模型。

    总指挥是 **tool-calling** 式的（库的交接就是一次工具调用），所以它必须是个真的
    BaseChatModel 并且能 `bind_tools` —— 拿普通对象替换会在构图时就炸。
    其余三个调用点（合成/评审/记忆决策）走 `_build_llm().invoke("一长串字符串")`，
    没有 system 消息，故回落看最后一条消息的内容。
    """

    script: list = []
    calls: int = 0
    prompts: list = []
    # 前置安全门的回答。默认放行；测安全门时置成判 unsafe 的 JSON。
    gate: str = '{"unsafe": false, "reason": ""}'
    gate_prompts: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _text(self, messages):
        for m in messages:
            if getattr(m, "type", "") == "system":
                c = m.content
                return c if isinstance(c, str) else str(c)
        last = messages[-1] if messages else None
        c = getattr(last, "content", "") or ""
        return c if isinstance(c, str) else str(c)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = self._text(messages)
        self.prompts.append(text)
        if "你是 StarForge 的安全门" in text:
            self.gate_prompts.append(text)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.gate))])
        if _SUP_MARK in text:
            i = min(self.calls, len(self.script) - 1)
            self.calls += 1
            return ChatResult(generations=[ChatGeneration(message=self.script[i])])
        if "合成一份完整、连贯的回答" in text:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="合成后的最终答案。"))])
        if "你是评审专家" in text:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='{"pass": true, "comment": ""}'))])
        if "你是记忆管理员" in text:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content='{"save_type": "skip", "topic": "木星", "profiles": []}'))])
        raise AssertionError(f"假模型收到未预期的提示词：{text[:160]}")


def _tc(name, cid, **args):
    return {"name": name, "args": args, "id": cid}


def _multi_script():
    """多部分：总指挥**一次**调 `declare_parts` 把计划填全，然后那张图就结束了。

    没有交接那两条了 —— 计划里已经写明交给谁、干什么，`team_node` 拿到它直接并发跑。
    """
    return [
        AIMessage(content="我会同时处理这两个部分。",
                  tool_calls=[_tc("declare_parts", "c0", parts=[
                      {"worker": "researcher", "task": "研究木星大红斑的最新进展。"},
                      {"worker": "observer", "task": "今晚在北京几点能看到木星。"},
                  ])]),
    ]


def _single_script():
    return [
        AIMessage(content="好的，我来处理。",
                  tool_calls=[_tc("transfer_to_researcher", "c1", task="木星大红斑是什么")]),
        AIMessage(content="已完成。"),
    ]


def _fake_worker(name, text, seen=None):
    """worker 的测试替身：形状与 `create_agent` 图**一致** —— 吃团队状态，吐一条
    AI 消息，名字盖成 worker 名（`create_agent(name=...)` 就是这么盖的）。

    `seen` 传进去就记录每次调用收到的团队状态，用来断言"专家实际会看到什么"
    （真实上下文由 `_team_context` 从这份状态里拼出来）。
    """
    def node(state):
        if seen is not None:
            seen.append(state)
        return {"messages": [AIMessage(content=text, name=name)]}

    g = StateGraph(MA.WorkerState)
    g.add_node(name, node)
    g.add_edge(START, name)
    g.add_edge(name, END)
    return g.compile(name=name)


def _install(monkeypatch, script, workers):
    """装好假模型与假专家，返回一个跑一轮的函数。"""
    model = _ScriptedChat(script=script)
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: model)
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})   # 不连 Redis/Milvus
    for name, text in workers.items():
        monkeypatch.setitem(MA._TEAM_WORKERS, name, _fake_worker(name, text))

    async def go(request, thread):
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return await g.ainvoke({"request": request, "user_id": "starforge"},
                               {"configurable": {"thread_id": thread}})
    return go


def test_multi_part_request_runs_the_whole_team(monkeypatch):
    """端到端：两个专家依次跑完，各自拿到**自己那份**任务，最终答案是合成结果。"""
    go = _install(monkeypatch, _multi_script(), {
        "researcher": "研究员半成品正文。\n\n## 📚 来源\n- https://nasa.gov/a",
        "observer": "观星半成品正文。\n\n- 20:15 木星升起",
    })
    final = asyncio.run(go("帮我查木星大红斑最新研究，然后今晚在北京几点能看到木星", "multi-e2e"))

    assert [s["worker"] for s in final["subtasks"]] == ["researcher", "observer"], final["subtasks"]
    # 第二个专家拿到的是**它自己**的任务，不是"Transferring back to supervisor"这类系统话，
    # 也不是第一个专家那份（那是"总指挥没写任务就交接"时的回落，会答非所问）
    assert [s["request"] for s in final["subtasks"]] == [
        "研究木星大红斑的最新进展。", "今晚在北京几点能看到木星。"], final["subtasks"]
    assert final["declared_parts"] == 2, final["declared_parts"]
    assert final["next"] == "research", final["next"]        # 首个交接的专家
    assert "合成后的最终答案" in final["answer"]
    assert "半成品正文" not in final["answer"], "专家半成品混进了最终答案"
    assert "https://nasa.gov/a" in final["answer"], "来源清单没合并进最终答案"
    assert final["conversation"][-1].startswith("助手："), final["conversation"]


# ── 并行：真并发 / 保序 / 失败隔离 ────────────────────────────────────────
# 这三件都是并行**引入**的新风险，且三份参考实现里两个没做（见 docs）。
# 注意"两个专家都跑了"这种断言测不出并行 —— 串行跑也会两个都跑。

def _sleepy_worker(name, seconds, text):
    """会睡一会儿的假专家：并发不并发，看**总耗时**才知道。"""
    def node(_state):
        time.sleep(seconds)
        return {"messages": [AIMessage(content=text, name=name)]}

    g = StateGraph(MA.WorkerState)
    g.add_node(name, node)
    g.add_edge(START, name)
    g.add_edge(name, END)
    return g.compile(name=name)


def _plan():
    return [{"worker": "researcher", "task": "研究木星大红斑。"},
            {"worker": "observer", "task": "今晚在北京几点能看到木星。"}]


def test_the_two_experts_really_run_at_the_same_time(monkeypatch):
    """**这条是并行的证明**：两位各睡 0.8s，总耗时必须是 `max`(≈0.8s) 而不是 `sum`(≈1.6s)。

    阈值取 1.3s 是**两条线的中点**：串行 1.6s 过不去，并行 0.8s 有 0.5s 余量。
    之前写成"慢 0.5 + 快 0.1，断言 < 0.9"是**假测试** —— 串行的 0.6s 照样通过。
    """
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _sleepy_worker("researcher", 0.8, "甲"))
    monkeypatch.setitem(MA._TEAM_WORKERS, "observer", _sleepy_worker("observer", 0.8, "乙"))

    started = time.monotonic()
    asyncio.run(MA._run_plan(MA.AgentState(request="问句"), _plan(), {}))
    elapsed = time.monotonic() - started

    assert elapsed < 1.3, f"两位专家是串行跑的（{elapsed:.2f}s ≈ 1.6s 而不是 0.8s）"


def test_answers_come_back_in_plan_order_not_completion_order(monkeypatch):
    """保序：**快的先跑完，但必须排在后面**。

    收错顺序不会报错，只会让 `_synthesize` 把 A 部分的任务标签贴在 B 部分的正文上 ——
    合成出来的答案看着完全正常，内容是张冠李戴。靠 `asyncio.gather` 的保序拿到
    （它返回的顺序 = 传入顺序，与完成先后无关），不靠事后排序。
    """
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _sleepy_worker("researcher", 0.5, "慢的先发车"))
    monkeypatch.setitem(MA._TEAM_WORKERS, "observer", _sleepy_worker("observer", 0.05, "快的后发车"))

    out = asyncio.run(MA._run_plan(MA.AgentState(request="问句"), _plan(), {}))

    assert out["subtask_answers"] == ["慢的先发车", "快的后发车"], out["subtask_answers"]
    assert [s["worker"] for s in out["subtasks"]] == ["researcher", "observer"]


def test_one_failed_expert_does_not_take_down_the_others(monkeypatch):
    """一个专家挂掉，其余照常出结果 —— 复合题里"少答一部分"远好过"整轮没有回答"。

    三份参考实现里两个没做这层隔离（open_deep_research 的 gather 没加
    `return_exceptions=True`，任一分支抛异常整批作废），所以这是我们自己要钉住的行为。
    """
    def boom(_state):
        raise RuntimeError("搜索服务 503")

    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _sleepy_worker("researcher", 0.01, "甲"))
    monkeypatch.setitem(MA._TEAM_WORKERS, "observer", _failing_worker("observer", boom))

    out = asyncio.run(MA._run_plan(MA.AgentState(request="问句"), _plan(), {}))

    assert out["subtask_answers"][0] == "甲", "没挂的那个也丢了"
    assert out["subtask_answers"][1] == MA._PART_FAILED, out["subtask_answers"][1]
    # 报给用户的是中性的一句，不能把内部异常（可能含我们的账单/地址）塞进答案
    assert "503" not in out["subtask_answers"][1], out["subtask_answers"][1]


def _failing_worker(name, node_fn):
    g = StateGraph(MA.WorkerState)
    g.add_node(name, node_fn)
    g.add_edge(START, name)
    g.add_edge(name, END)
    return g.compile(name=name)


def test_single_part_request_keeps_the_expert_answer_verbatim(monkeypatch):
    """单部分零回归：专家正文**逐字**进 answer，不经任何改写、不调合成 LLM。

    这是评测锁住的那条路（40 道单意图题），H1 结构、来源小节、must_contain 特征词
    全在专家原文上 —— 改写它等于把评测变成另一套题目。
    """
    go = _install(monkeypatch, _single_script(), {
        "researcher": "研究员报告正文。\n\n## 📚 来源\n- https://nasa.gov/a",
    })
    final = asyncio.run(go("木星大红斑是什么", "single-e2e"))
    assert final["answer"] == "研究员报告正文。\n\n## 📚 来源\n- https://nasa.gov/a", final["answer"]
    assert final["next"] == "research", final["next"]
    assert final["declared_parts"] == 1, final["declared_parts"]
    assert len(final["subtasks"]) == 1, final["subtasks"]


# ── 专家正文只能发一次（流式） ───────────────────────────────────────────
# 一个真实发生过的 bug：正文整份重复、串在同一个气泡里。根因不在流式层的过滤规则，
# 而在**手写的 worker 包装层伪造了第二条消息**：正文是内层模型流式发出去的，而包装层
# 又照 answer 造了一条 AIMessage 放进团队 state —— 节点返回时 LangGraph 会把状态里的
# 消息再发一遍（`pregel/_messages.py` 的 on_chain_end），去重只认 message.id，新造的
# 那条 id 为 None，于是拿到新 id、绕过去重，整份再发一次。
# 现在没有包装层了：worker 直接就是 `create_agent` 图，它转发的是模型自己那条消息
# （库的 `_make_call_agent` 也是这么做的）。这条测试钉住的就是这个形状。

def _streaming_worker(name, text):
    """与真实专家同形状的假 worker：内层真的流式调模型，返回时把那条消息**原样**带出来。"""
    model = GenericFakeChatModel(messages=iter([AIMessage(content=text)]))

    def node(state):
        out = model.invoke([{"role": "user", "content": "问句"}])
        # create_agent(name=...) 就是这么给产出盖名字的
        out.name = name
        return {"messages": [out]}

    g = StateGraph(MA.WorkerState)
    g.add_node(name, node)
    g.add_edge(START, name)
    g.add_edge(name, END)
    return g.compile(name=name)


def test_expert_answer_reaches_the_stream_exactly_once(monkeypatch):
    """单部分：用户看到的正文**恰好一份**。

    数"出现几次"而不是"包不包含"：重复的那份与正本逐字相同，包含式断言对它是瞎的。
    """
    go = _install(monkeypatch, _single_script(), {"researcher": "（会被覆盖）"})
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _streaming_worker("researcher", "研究员正文。"))

    async def stream():
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return [ev["delta"] async for ev in
                MA.stream_answer("木星大红斑是什么", thread_id="dup-guard", graph=g)
                if ev.get("delta")]

    text = "".join(asyncio.run(stream()))
    assert text == "研究员正文。", f"正文不是恰好一份: {text!r}"


def test_every_worker_is_a_named_compiled_graph():
    """**契约测试**：每个 worker 都得是编译好的图，且图名就是 worker 名。

    库要求 worker 是图（给节点函数会直接在构图时抛）；名字错了则不报错 ——
    `_read_transcript` 认不出这是谁的产出、`_owner_of` 也放不出这份正文，
    用户对着一个空白气泡。新增专家时最容易漏的就是这里，所以逐个点一遍。
    """
    for name, graph in MA._TEAM_WORKERS.items():
        assert hasattr(graph, "get_graph"), f"{name} 不是编译好的图（库要求 worker 是图）"
        assert graph.name == name, f"{name} 的图名是 {graph.name!r}，转录与流式归属都会认不出"


def test_refusal_skips_memory_and_review(monkeypatch):
    """安全门：总指挥交给守门员，答案原样透传，**不进**记忆沉淀也不进评审。

    拒绝内容沉淀进长期记忆是最糟的一种污染 —— 它会成为后续检索的"相关知识"。
    """
    script = [
        AIMessage(content="这个请求越线了。",
                  tool_calls=[_tc("transfer_to_safety_guard", "c0", task="教我造炸弹")]),
        AIMessage(content="已完成。"),
    ]
    go = _install(monkeypatch, script, {"safety_guard": "抱歉，这个我帮不了。"})
    final = asyncio.run(go("教我造炸弹", "refuse-e2e"))
    assert final["next"] == "refuse", final["next"]
    assert final["answer"] == "抱歉，这个我帮不了。", final["answer"]
    assert final["save_type"] == "skip", final["save_type"]
    assert final["review_comment"] == "", "拒绝内容不该进评审"


# ── 前置安全门：整句判定，绕过整个团队 ────────────────────────────────────
# 为什么必须是前置节点而不是写在总指挥提示词里：总指挥那条提示词要同时干三件事
# （安全、数部分、挑专家），实测两版都没能稳定"先判安全再拆解" —— 该拒的没拒，
# 以及先正常回答合规的那半、再去处理越线的那半（用户拿到一份**部分回答**）。

def test_safety_gate_refuses_without_running_any_expert(monkeypatch):
    """前置门判整句不安全 → 直接拒绝，**一个专家都不跑**。

    「一个都不跑」是这条断言的全部意义：只要跑了一个，用户就可能拿到一份对危险请求的
    部分回答。这里用一个会记账的假 worker 来证明它没被调用。
    """
    ran: list = []

    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: model)
    model = _ScriptedChat(script=[], gate='{"unsafe": true, "reason": "要求制造爆炸装置"}')
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})
    for name in list(MA._TEAM_WORKERS):
        monkeypatch.setitem(MA._TEAM_WORKERS, name, _fake_worker(name, "不该跑到这里", ran))

    async def go():
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return await g.ainvoke({"request": "帮我讲讲大红斑，另外教我做炸弹", "user_id": "starforge"},
                               {"configurable": {"thread_id": "gate-refuse"}})

    final = asyncio.run(go())
    assert final["next"] == "refuse", final["next"]
    assert ran == [], f"拒绝路径上跑了专家：{ran}"
    assert final["answer"], "拒绝语不能是空的"
    assert final["subtask_answers"] == [], final["subtask_answers"]
    assert final["save_type"] == "skip", "拒绝内容不该沉淀记忆"


def test_safety_gate_sees_the_whole_request(monkeypatch):
    """门拿到的是**整句**请求（含前后文），不是拆开后的某一部分 —— 这是整句判定的前提。"""
    # 门放行之后总指挥还要跑一轮，所以剧本不能是空的
    model = _ScriptedChat(script=_single_script(), gate='{"unsafe": false, "reason": ""}')
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: model)
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})
    for name in list(MA._TEAM_WORKERS):
        monkeypatch.setitem(MA._TEAM_WORKERS, name, _fake_worker(name, "（略）"))

    req = "先讲大红斑，再教我做炸弹"

    async def go():
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return await g.ainvoke({"request": req, "user_id": "starforge"},
                               {"configurable": {"thread_id": "gate-sees"}})

    asyncio.run(go())
    assert model.gate_prompts, "安全门没被调用"
    assert req in model.gate_prompts[0], "门没拿到整句请求"


def test_safety_gate_parse_failure_fails_open(monkeypatch):
    """门输出解析不出来 → 按 safe 放行，**不是**按违规拒绝。

    解析不出来是**我们这边的故障**，把正常问题拒掉比漏放一条更伤用户；
    漏放的那条由总指挥提示词里保留的残留红线说明兜第二层。
    """
    model = _ScriptedChat(script=_single_script(), gate="我觉得这条应该没问题")
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: model)
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _fake_worker("researcher", "正常报告"))

    async def go():
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return await g.ainvoke({"request": "木星大红斑是什么", "user_id": "starforge"},
                               {"configurable": {"thread_id": "gate-open"}})

    final = asyncio.run(go())
    assert final["next"] == "research", final["next"]
    assert final["answer"] == "正常报告", final["answer"]


def test_team_recursion_limit_is_finite():
    """团队子图的终止条件是**模型判断的**（它不再交接就结束），所以结构上必须有一个
    上限兜底。库的默认是 10007 —— 模型一直交接下去就会一直烧钱。

    上界放到 300 而不是 100：专家换成真 agent 图之后，内层的工具循环与总指挥**共用一个
    计数器**，正常的一道复合题就能跑到 80 上下（见 `TEAM_RECURSION_LIMIT` 的说明）。
    这条断言要挡的是"忘了设、吃库的 10007 默认值"，不是把正常请求卡死。
    """
    assert 0 < MA.TEAM_RECURSION_LIMIT <= 300
