"""多部分请求（总指挥派多个专家）的接线、还原与合成。全部离线，不调 LLM。"""

import asyncio
import inspect
import time

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

import starforge.orchestration.multiagent as MA


def _sup(text="", tool=None, cid="c0", task=None):
    """总指挥的一条消息。带 `tool` 时 = 它调了一次 worker 工具，任务在**参数**里。"""
    calls = []
    if tool:
        calls = [{"name": tool, "args": ({} if task is None else {"task": task}), "id": cid}]
    return AIMessage(content=text, tool_calls=calls)


def _worker_reply(worker, text, cid="c0"):
    """worker 工具的**返回值** —— 专家的正文就是以 ToolMessage 的形式回到总指挥历史里的。"""
    return ToolMessage(content=text, name=f"transfer_to_{worker}", tool_call_id=cid)


# ── 交接轨迹还原 ──────────────────────────────────────────────────────────

def test_transcript_pairs_task_with_answer_in_order():
    """轨迹必须按发生顺序配对：任务在工具**参数**里，答复是那条**ToolMessage**。"""
    msgs = [
        AIMessage(content="用户问题"),
        _sup("", "transfer_to_researcher", "c1", task="研究木星大红斑。"),
        _worker_reply("researcher", "研究报告正文", "c1"),
        _sup("", "transfer_to_observer", "c2", task="今晚在北京几点看木星。"),
        _worker_reply("observer", "观星计划正文", "c2"),
        _sup("已完成。"),
    ]
    out = MA._read_transcript(msgs)
    assert [r["worker"] for r in out] == ["researcher", "observer"], out
    assert [r["task"] for r in out] == ["研究木星大红斑。", "今晚在北京几点看木星。"], out
    assert [r["answer"] for r in out] == ["研究报告正文", "观星计划正文"], out


def test_transcript_does_not_take_the_task_from_supervisor_prose():
    """任务**只**认工具的 `task` 参数，不认总指挥消息的正文。"""
    out = MA._read_transcript([
        _sup("我会按顺序处理这两个部分。", "transfer_to_researcher", "c1",
             task="研究木星大红斑的最新进展。"),
        _worker_reply("researcher", "报告", "c1"),
    ])
    assert out[0]["task"] == "研究木星大红斑的最新进展。", out

    # 参数里没带 task → 记成空，由调用方回落原始请求；**不能**把正文的过渡话当任务
    out2 = MA._read_transcript([
        _sup("我会按顺序处理这两个部分。", "transfer_to_researcher", "c1"),
        _worker_reply("researcher", "报告", "c1"),
    ])
    assert out2[0]["task"] == "", out2


def test_supervisor_closing_is_not_mistaken_for_an_expert_report():
    """专家的正文是 **ToolMessage**，总指挥的收尾是 **AIMessage**；两者不能混。"""
    msgs = [
        _sup("", "transfer_to_researcher", "c1", task="任务"),
        _worker_reply("researcher", "真正的报告", "c1"),
    ]
    assert MA._supervisor_final(msgs) == "", "把专家正文当成总指挥的收尾话了"
    # 总指挥自己说的话仍然取得到
    msgs.append(AIMessage(content="以上就是全部内容。", name="supervisor"))
    assert MA._supervisor_final(msgs) == "以上就是全部内容。"


def test_transcript_ignores_supervisor_closing_without_new_handoff():
    """总指挥的收尾消息没有 tool_call，**不能**生成一条新记录。"""
    msgs = [
        _sup("", "transfer_to_researcher", "c1", task="任务"),
        _worker_reply("researcher", "报告", "c1"),
        _sup("以上就是全部内容。"),
    ]
    out = MA._read_transcript(msgs)
    assert len(out) == 1 and out[0]["task"] == "任务", out


def test_transcript_is_empty_when_nothing_was_handed_off():
    """总指挥一个专家都没派（它直接回答了）→ 空轨迹，由 team_node 回落 chat。"""
    assert MA._read_transcript([AIMessage(content="你好呀")]) == []


def test_worker_task_is_the_message_just_before_the_handoff():
    """第二个 worker 拿到的必须是**它自己**的任务，不是第一个那份。"""
    msgs = [
        _sup("", "transfer_to_researcher", "c1", task="第一个任务"),
        _worker_reply("researcher", "第一份报告", "c1"),
        _sup("", "transfer_to_observer", "c2", task="第二个任务"),
        _worker_reply("observer", "", "c2"),
    ]
    out = MA._read_transcript(msgs)
    assert out[-1] == {"worker": "observer", "task": "第二个任务", "answer": ""}, out


def test_worker_tool_carries_the_task_as_a_required_argument():
    """worker 工具的 `task` 必须是**必填参数**（schema 层强制）。"""
    t = MA._worker_tool("researcher", "研究员")
    names = set(t.args)
    assert "task" in names, names
    # 注入的两个参数不该出现在模型看到的 schema 里
    assert not names & {"state", "config"}, names
    assert t.args["task"].get("type") == "string", t.args


def test_worker_tool_is_a_plain_async_tool():
    """worker 工具是个**普通 async 工具**，不做任何消息历史手术。"""
    t = MA._worker_tool("researcher", "研究员")
    assert inspect.iscoroutinefunction(t.coroutine), "worker 工具要 await 专家图，必须是 async"
    assert set(t.args) == {"task"}, f"除 task 外只该有注入参数: {set(t.args)}"


def test_every_worker_has_a_tool_named_after_it():
    """七个 worker 各有一个工具，名字与 `_TOOL_TO_WORKER` 对得上。"""
    assert set(MA._TEAM_WORKERS) == set(MA._TOOL_TO_WORKER.values()), "映射表与 worker 对不上"
    for name in MA._TEAM_WORKERS:
        t = MA._worker_tool(name, MA._TEAM_EXPERTS[name])
        assert t.name == f"transfer_to_{name}", t.name
        assert MA._TOOL_TO_WORKER[t.name] == name


def test_routing_criteria_live_in_the_tool_descriptions():
    """路由判据必须写在**工具描述**里，且每个专家一条、不能漏。"""
    assert set(MA._TEAM_EXPERTS) == set(MA._TEAM_WORKERS), "每个 worker 都要有一条判据"
    for name, desc in MA._TEAM_EXPERTS.items():
        t = MA._worker_tool(name, desc)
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
    """没声明 → 1（**不压制**）。"""
    assert MA.declared_parts([]) == 1
    assert MA.declared_parts([AIMessage(content="随便说点什么")]) == 1


def test_declared_parts_reads_the_tool_receipt():
    assert MA.declared_parts([_declared(2)]) == 2


def test_declared_parts_takes_the_latest_declaration():
    """模型可能声明两次（第二次改口）—— 取最后一次。"""
    assert MA.declared_parts([_declared(2), _declared(3)]) == 3


def _declare(part_count):
    """直接调工具函数，绕过注入参数（与 worker 工具那几条测试同一个手法）。"""
    return MA.declare_parts.func(part_count=part_count, tool_call_id="d1")


def test_declare_parts_only_reports_the_count():
    """只报数：**不写计划、不导航**。下一步派谁由总指挥在循环里自己决定。"""
    cmd = _declare(2)
    assert not cmd.goto, f"不该自己导航: {cmd.goto!r}"
    assert "plan" not in (cmd.update or {}), "不该再产出计划了"
    receipt = cmd.update["messages"][-1]
    assert receipt.name == "declare_parts", receipt.name
    # 回执正文必须保持 `共 N 个部分`：declared_parts 靠它解析，流式层靠它决定压不压制
    assert MA.declared_parts([receipt]) == 2, receipt.content


def test_declare_parts_clamps_to_max_subtasks():
    """模型幻觉出十几个部分时夹到上限：这个数是流式层压不压制的开关，越界会让它抖。"""
    receipt = _declare(MA.MAX_SUBTASKS + 3).update["messages"][-1]
    assert MA.declared_parts([receipt]) == MA.MAX_SUBTASKS, receipt.content
    assert MA.declared_parts([_declared(99)]) == MA.MAX_SUBTASKS


def test_declare_parts_refuses_single_part():
    """只有 1 个部分时不声明 —— 单部分走的就是普通交接，不需要计数。"""
    assert isinstance(_declare(1), str)
    assert isinstance(_declare(0), str)
    assert isinstance(_declare("胡说"), str)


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
    """来源清单由**代码**合并，不交给模型。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM("合成后的一份答案，没写来源小节。"))
    out = asyncio.run(MA.compose_node(_synth_state()))
    assert "https://nasa.gov/a" in out["answer"]
    assert "https://b.com/b" in out["answer"]
    assert out["answer"].count("📚 来源") == 1, out["answer"]


def test_compose_falls_back_to_concatenation_on_empty_output(monkeypatch):
    """合成输出为空 → 退回直接拼接：分开看着乱，但内容全在。"""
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
    """单部分：**逐字**用专家原文，且**一次 LLM 都不调**。"""
    def _boom(*a, **kw):
        raise AssertionError("单部分路径不该调 LLM")
    monkeypatch.setattr(MA, "_build_llm", _boom)
    s = MA.AgentState(request="木星大红斑是什么", next="research",
                      subtasks=[{"route": "research", "worker": "researcher", "request": "x"}],
                      subtask_answers=["研究员报告正文\n\n## 📚 来源\n- https://nasa.gov/a"])
    out = asyncio.run(MA.compose_node(s))
    assert out["answer"] == "研究员报告正文\n\n## 📚 来源\n- https://nasa.gov/a", out["answer"]


def test_compose_writes_the_conversation_once(monkeypatch):
    """conversation 由 compose **统一**补（这是它唯一的写入点）。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM("合成"))
    out = asyncio.run(MA.compose_node(_synth_state()))
    assert len(out["conversation"]) == 2, out["conversation"]
    assert out["conversation"][0] == "用户：研究木星大红斑，然后今晚在北京看木星"
    # 存的必须与展示的**同一份文本**（含末尾补的来源小节），否则记忆里的出处对不上
    assert out["conversation"][1] == "助手：" + out["answer"], out["conversation"]


def test_the_expert_answers_the_task_the_supervisor_wrote(monkeypatch):
    """专家作答的是**总指挥写的 `task`**，不是整句原话。

    这是 `agent.as_tool()` 的标准语义：子代理只看到 manager 生成的 brief。
    上一版走过"单部分回落到原句"的回头路（当时是为了避开改写引起的取数漂移），
    但往返模式下每一步交接都是总指挥看过前面产出后定的 —— 再回落到原句，
    多部分里每位专家都会把整个复合问题重答一遍。改写漂移改由提示词约束：
    "单部分的 task 就用用户原话"。
    """
    seen: list = []
    script = [
        AIMessage(content="好的。", tool_calls=[_tc("transfer_to_researcher", "c1",
                                                   task="用户的原话")]),
        AIMessage(content="已完成。"),
    ]
    go = _install(monkeypatch, script, {"researcher": "正文"})
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _fake_worker("researcher", "正文", seen))
    asyncio.run(go("用户的原话", "orig-req"))
    assert [MA._task_text(st) for st in seen] == ["用户的原话"], seen


def test_a_task_less_handoff_falls_back_to_the_original_request():
    """没给 task（快路径/兜底）时才回落到原句 —— 专家不能收到空问题。"""
    st = MA.AgentState(request="木星大红斑是什么", task="")
    assert MA._task_text(st) == "木星大红斑是什么"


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
    """按提示词分派的假 chat 模型。"""

    script: list = []
    calls: int = 0
    prompts: list = []
    # 每次总指挥调用时看到的**完整消息历史** —— 验"专家产出有没有回到总指挥"就靠它。
    histories: list = []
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
            self.histories.append(list(messages))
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
    """多部分：报总数 → 派第一个 → **看到产出** → 派第二个 → 收尾。

    这就是 supervisor 与专家的**逐轮往返**：每个交接工具返回后模型都会被再叫一次。
    """
    return [
        AIMessage(content="这个请求有两个部分。",
                  tool_calls=[_tc("declare_parts", "c0", part_count=2)]),
        AIMessage(content="先查大红斑。",
                  tool_calls=[_tc("transfer_to_researcher", "c1",
                                  task="研究木星大红斑的最新进展。")]),
        AIMessage(content="再算今晚的可见时间。",
                  tool_calls=[_tc("transfer_to_observer", "c2",
                                  task="今晚在北京几点能看到木星。")]),
        AIMessage(content="已完成。"),
    ]


def _single_script():
    return [
        AIMessage(content="好的，我来处理。",
                  tool_calls=[_tc("transfer_to_researcher", "c1", task="木星大红斑是什么")]),
        AIMessage(content="已完成。"),
    ]


def _fake_worker(name, text, seen=None):
    """worker 的测试替身：吃团队状态、吐一条 AIMessage（形状与 create_agent 图一致）。"""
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
# ── 逐轮往返：总指挥每拿到一份产出都要"真的看到" ──────────────────────────
# 这是 supervisor 语义的**唯一**保障。丢了它，总指挥就是闭眼派活：
# 问它"下一个该派谁、task 里该带什么数据"，它只能猜。

def test_the_supervisor_sees_each_expert_answer_between_handoffs(monkeypatch):
    """派第二位专家**之前**，第一位专家的完整正文已经进了模型上下文。"""
    model = _ScriptedChat(script=_multi_script())
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: model)
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _fake_worker(
        "researcher", "研究员正文：大红斑最长轴约 1.4 万公里。"))
    monkeypatch.setitem(MA._TEAM_WORKERS, "observer", _fake_worker(
        "observer", "观星正文：20:15 升起。"))

    async def go():
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return await g.ainvoke(
            {"request": "帮我查木星大红斑最新研究，然后今晚在北京几点能看到木星"},
            {"configurable": {"thread_id": "roundtrip"}})

    asyncio.run(go())

    # 第 3 次总指挥调用 = 刚拿到研究员产出、正要决定下一位
    third = model.histories[2]
    answers = [m.content or "" for m in third if getattr(m, "type", "") == "tool"]
    assert any("1.4 万公里" in a for a in answers), \
        f"研究员正文没回到总指挥，它只能猜：{answers[-3:]}"


def test_multi_part_runs_the_experts_in_handoff_order(monkeypatch):
    """往返是**串行**的：研究员先跑完，观星专家才被叫到。"""
    go = _install(monkeypatch, _multi_script(), {
        "researcher": "研究员正文。", "observer": "观星正文。"})
    final = asyncio.run(go("帮我查木星大红斑最新研究，然后今晚在北京几点能看到木星", "order"))

    assert [s["worker"] for s in final["subtasks"]] == ["researcher", "observer"], final["subtasks"]
    assert final["subtask_answers"] == ["研究员正文。", "观星正文。"], final["subtask_answers"]
    assert final["declared_parts"] == 2, final["declared_parts"]


def _tool_state(n):
    """n 次交接之后的状态形状。专家名循环使用，上限取任意值都成立。"""
    names = list(MA._TEAM_WORKERS)
    return {"messages": [ToolMessage(content="产出",
                                     name=f"transfer_to_{names[i % len(names)]}",
                                     tool_call_id=f"c{i}")
                         for i in range(n)]}


def test_handoff_cap_stops_the_loop():
    """交接次数到上限就收尾 —— 这一层必须是**确定性**的，不能指望提示词。"""
    assert MA._HandoffCap._decision(_tool_state(0)) is None
    assert MA._HandoffCap._decision(_tool_state(1)) is None
    assert MA._HandoffCap._decision(_tool_state(MA.MAX_SUBTASKS)) == {"jump_to": "end"}


def test_declare_parts_receipt_does_not_count_as_a_handoff():
    """`declare_parts` 的回执不该被算成交接次数，否则上限会提前一格。"""
    st = {"messages": [ToolMessage(content="已声明共 3 个部分。", name="declare_parts",
                                   tool_call_id="d1")]}
    assert MA._HandoffCap._decision(st) is None


def _failing_worker(name, node_fn):
    g = StateGraph(MA.WorkerState)
    g.add_node(name, node_fn)
    g.add_edge(START, name)
    g.add_edge(name, END)
    return g.compile(name=name)


def test_a_failing_expert_returns_a_neutral_message(monkeypatch):
    """一位专家挂掉 → 总指挥拿到一句中性说明，可以补派或收尾；整轮不炸。"""
    def boom(_state):
        raise RuntimeError("搜索服务 503")

    go = _install(monkeypatch, _single_script(), {})
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _failing_worker("researcher", boom))

    final = asyncio.run(go("木星大红斑是什么", "boom"))

    assert final["subtask_answers"] == [MA._PART_FAILED], final["subtask_answers"]
    # 内部异常（可能含账单/地址）绝对不能进到用户可见的正文里
    assert "503" not in final["subtask_answers"][0]


# ── 并发：同一轮发多个交接工具，运行时同时跑 ─────────────────────────────
# 这是**唯一**的并发路径：没有额外的批量工具，全靠"一轮多个 tool_call"，
# 所以这条测试必须钉死，不然哪天运行时变串行了没人发现。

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


def test_two_handoffs_in_one_turn_also_run_in_parallel(monkeypatch):
    """模型**同一轮**发两个交接工具时，运行时是并发的。"""
    script = [
        AIMessage(content="两个不相干的部分。", tool_calls=[
            _tc("transfer_to_researcher", "c1", task="甲任务"),
            _tc("transfer_to_observer", "c2", task="乙任务")]),
        AIMessage(content="已完成。"),
    ]
    go = _install(monkeypatch, script, {})
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _sleepy_worker("researcher", 0.4, "甲"))
    monkeypatch.setitem(MA._TEAM_WORKERS, "observer", _sleepy_worker("observer", 0.4, "乙"))

    started = time.monotonic()
    final = asyncio.run(go("两个互不相干的问题", "two-calls"))
    elapsed = time.monotonic() - started

    assert elapsed < 0.75, f"一轮两个 tool_call 却是串行跑的（{elapsed:.2f}s ≈ 0.8s）"
    assert final["subtask_answers"] == ["甲", "乙"], final["subtask_answers"]
