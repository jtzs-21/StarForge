"""复合请求（supervisor 拆多个子任务）的规划解析与合成。全部离线，不调 LLM。

这些不变量错了不会在单意图测试里露头，但每一条都有明确的用户可见后果：
拆多了 → 评测的反向工具断言把单意图题目判挂；来源丢了 → 记忆沉淀没有出处；
子任务请求没改写 → 每个专家都把整个复合问题重答一遍。
"""

import starforge.orchestration.multiagent as MA

_PLAN = [
    {"route": "research", "request": "木星大红斑最新研究", "label": "研究"},
    {"route": "observe", "request": "今晚在北京几点能看到木星", "label": "观测"},
]


# ── 规划解析 ──────────────────────────────────────────────────────────────

def test_plan_drops_illegal_and_refuse_subtasks():
    """非法路由与 refuse 子任务直接丢掉：refuse 是**整体**安全判定，
    局部拒绝会让"前半句合规、后半句敏感"的请求只答一半。"""
    out = MA._plan_subtasks({"subtasks": [
        {"route": "astrology", "request": "算命", "label": "算命"},
        {"route": "refuse", "request": "造炸弹", "label": "拒绝"},
        {"route": "research", "request": "木星", "label": "研究"},
    ]})
    assert [s["route"] for s in out] == ["research"], out


def test_plan_truncates_to_max_subtasks():
    """模型幻觉出十几项时截断，不让它进 state（会跟着 checkpoint 落库）。"""
    many = [{"route": r, "request": "x", "label": "x"}
            for r in ("research", "observe", "data", "teach", "person")]
    out = MA._plan_subtasks({"subtasks": many})
    assert len(out) <= MA.MAX_SUBTASKS, out


def test_plan_collapses_same_route():
    """同一路由的两项塌缩成一个。

    评测的反向工具断言是**整轮全局**的：observe 类题目的 allowed_tools 只有
    observe_sky，同轮再跑一次会搜索的专家，search_web 立刻变成 forbidden。
    两个 research 子任务也只是把搜索成本翻倍、信息几乎不增。
    """
    out = MA._plan_subtasks({"subtasks": [
        {"route": "research", "request": "木星", "label": "A"},
        {"route": "research", "request": "土星", "label": "B"},
    ]})
    assert len(out) == 1, out


def test_count_subtasks_defaults_to_one_on_garbage():
    """流式层判定：解析不出来一律按 1 个。

    这个默认值的方向**不能反**：循环模式会压制专家正文，把单意图误判成循环会让用户
    拿到空白回答（图里根本没有 synthesize 节点）；反过来误判成单意图只是多流一段正文。
    """
    assert MA.count_subtasks("") == 1
    assert MA.count_subtasks("我觉得应该研究一下") == 1
    assert MA.count_subtasks('{"next":"refuse"}') == 1


def test_count_subtasks_agrees_with_plan():
    """流式层与图上调度必须同源 —— 两边分叉的症状是回答整个空白。"""
    text = '{"next":"research","subtasks":' + str(_PLAN).replace("'", '"') + "}"
    assert MA.count_subtasks(text) == len(MA._plan_subtasks(MA.extract_json(text)))


# ── 子任务路由/请求的读取 ─────────────────────────────────────────────────

def _loop_state(**kw):
    return MA.AgentState(request="研究木星，然后今晚在北京看木星",
                         next="research", subtasks=_PLAN, **kw)


def test_current_route_follows_the_cursor_not_next():
    """`state.next` 被钉成 subtasks[0].route（评测要读单值），循环到第二圈时它还是第一个的
    —— 照它走会让第二个子任务被送去第一个专家，而且不报错。"""
    assert MA._current_route(_loop_state(cursor=0)) == "research"
    assert MA._current_route(_loop_state(cursor=1)) == "observe"


def test_current_request_is_the_rewritten_subtask_request():
    """专家要拿到**改写后自包含**的子问题，否则它会把整个复合问题重答一遍。"""
    assert MA._current_request(_loop_state(cursor=1)) == "今晚在北京几点能看到木星"


def test_current_request_falls_back_to_original_request():
    """规划器没给 request 时回落原始请求（单意图路径就是这么走的）。"""
    s = MA.AgentState(request="原问题", next="research",
                      subtasks=[{"route": "research", "request": "", "label": ""}])
    assert MA._current_request(s) == "原问题"


def test_loop_mode_never_uses_the_memory_agent():
    """循环模式禁用「记忆回答版」专家：记忆是按**原始请求**检索的，命中的是子任务 A，
    却会让子任务 B（比如问"最新"的那个）也失去搜索工具。"""
    assert MA._use_memory_agent(MA.AgentState(request="x", memory_high=True)) is True
    assert MA._use_memory_agent(_loop_state(memory_high=True)) is False


def test_loop_mode_writes_no_conversation():
    """循环模式不写 conversation：它会被拼进**每个**专家的系统提示词，
    三个子任务就会把前两份长报告当成"上一轮对话"喂给第三个专家。"""
    assert "conversation" not in MA._expert_result(_loop_state(), "半成品")
    assert "conversation" in MA._expert_result(MA.AgentState(request="x"), "正文")


# ── 合成 ──────────────────────────────────────────────────────────────────

class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    def invoke(self, _prompt):
        return type("R", (), {"content": self.payload})()


def _synth_state(**kw):
    return MA.AgentState(
        request="研究木星大红斑，然后今晚在北京看木星",
        next="research", subtasks=_PLAN, cursor=2,
        subtask_answers=[
            "研究报告正文。\n\n## 📚 来源\n- https://nasa.gov/a",
            "观测计划正文。\n\n## 📚 来源\n- https://b.com/b",
        ], **kw)


def test_synthesize_merges_sources_even_if_the_llm_drops_them(monkeypatch):
    """来源清单由**代码**合并，不交给模型。

    主编排漏抄一节时，记忆沉淀的出处（topic_sources 是从 answer 里抓 URL 的）和评测的
    must_have_sources 会一起静默失败 —— 而"少写了一节"看起来完全正常，没人会发现。
    """
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM("合成后的一份答案，没写来源小节。"))
    out = MA.synthesize_node(_synth_state())
    assert "https://nasa.gov/a" in out["answer"]
    assert "https://b.com/b" in out["answer"]
    assert out["answer"].count("📚 来源") == 1, out["answer"]


def test_synthesize_falls_back_to_concatenation_on_empty_output(monkeypatch):
    """合成输出为空 → 退回直接拼接：分开看着乱，但内容全在。
    返回空串会让用户对着一个空白气泡，还往记忆里沉淀一条空记录。"""
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM("   "))
    out = MA.synthesize_node(_synth_state())
    assert "研究报告正文" in out["answer"] and "观测计划正文" in out["answer"]


def test_synthesize_appends_no_sources_section_when_there_are_none(monkeypatch):
    """两部分都没有 URL 时不该冒出一个空标题。"""
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM("合成答案。"))
    s = MA.AgentState(request="x", subtasks=_PLAN, cursor=2,
                      subtask_answers=["甲", "乙"])
    assert "📚 来源" not in MA.synthesize_node(s)["answer"]


# ── 端到端（离线）：循环真的跑起来了 ──────────────────────────────────────
# 单元测试锁得住每个零件，锁不住**接线**：条件边的目标名、游标推进、状态 reducer
# 三者之一写错时，单意图那条边完全不受影响，只有真跑一遍复合请求才看得见。

class _Reply:
    def __init__(self, content):
        self.content = content


class _PromptRoutedLLM:
    """按提示词内容分派回复 —— 图上还有 supervisor/评审/记忆决策/闲聊四个 LLM 调用点，
    只认内容的假 LLM 才是真的在替它们各自作答。"""

    def invoke(self, prompt):
        if "拆解成子任务" in prompt:
            return _Reply('{"next":"research","subtasks":['
                          '{"route":"research","request":"木星大红斑最新研究","label":"研究"},'
                          '{"route":"observe","request":"今晚在北京几点能看到木星","label":"观测"}]}')
        if "合成一份完整、连贯的回答" in prompt:
            assert "木星大红斑最新研究" in prompt and "今晚在北京几点能看到木星" in prompt
            return _Reply("## 木星观测\n两部分的合成结果。")
        if "你是评审专家" in prompt:
            return _Reply('{"pass": true, "comment": ""}')
        if "你是记忆管理员" in prompt:
            return _Reply('{"save_type": "skip", "topic": "木星", "profiles": []}')
        raise AssertionError(f"假 LLM 收到未预期的提示词：{prompt[:120]}")


class _FakeAgent:
    def __init__(self, text, log):
        self._text = text
        self._log = log

    def invoke(self, payload):
        self._log.append(payload["messages"][-1]["content"])
        return {"messages": [type("M", (), {"type": "ai", "content": self._text})()]}


def test_compound_request_runs_the_whole_loop(monkeypatch):
    """端到端：两个子任务依次跑完，各自拿到**改写过的**子问题，最终答案是合成结果。"""
    import asyncio

    from langgraph.checkpoint.memory import InMemorySaver

    seen: list[str] = []
    monkeypatch.setattr(MA, "_build_llm", _PromptRoutedLLM)
    monkeypatch.setattr(MA, "_today_text", lambda: "")
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)          # 不写记忆库/画像
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})   # 不连 Redis/Milvus
    monkeypatch.setattr(MA, "researcher_agent", _FakeAgent("研究员半成品正文", seen))
    monkeypatch.setattr(MA, "observer_agent", _FakeAgent("观星半成品正文", seen))

    async def go():
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return await g.ainvoke(
            {"request": "帮我查木星大红斑最新研究，然后今晚在北京几点能看到木星",
             "user_id": "starforge"},
            {"configurable": {"thread_id": "compound-e2e"}},
        )

    final = asyncio.run(go())
    # 两个专家都被调到，且各自拿到的是**改写后自包含**的子问题 ——
    # 拿到原始复合问题的话每个专家都会把整题重答一遍（成本翻倍且答不对）
    assert seen == ["木星大红斑最新研究", "今晚在北京几点能看到木星"], seen
    assert "两部分的合成结果" in final["answer"]
    assert "半成品正文" not in final["answer"], "专家半成品混进了最终答案"
    assert final["cursor"] == 2, final["cursor"]         # 游标走满，循环正常终止
    assert final["conversation"][-1].startswith("助手："), final["conversation"]


def test_single_intent_never_enters_the_loop(monkeypatch):
    """单意图零回归：supervisor 只给一个子任务时，专家正文**直达** answer，
    不经过 collect/synthesize（少一次 LLM 往返，且行为与改动前一致）。"""
    import asyncio

    from langgraph.checkpoint.memory import InMemorySaver

    seen: list[str] = []

    class _Single(_PromptRoutedLLM):
        def invoke(self, prompt):
            if "拆解成子任务" in prompt:
                return _Reply('{"next":"research","subtasks":['
                              '{"route":"research","request":"木星大红斑","label":"研究"}]}')
            return super().invoke(prompt)

    monkeypatch.setattr(MA, "_build_llm", _Single)
    monkeypatch.setattr(MA, "_today_text", lambda: "")
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)
    monkeypatch.setattr(MA, "load_memory_node", lambda state: {})
    monkeypatch.setattr(MA, "researcher_agent", _FakeAgent("研究员报告正文", seen))

    async def go():
        g = await MA.build_multiagent(checkpointer=InMemorySaver())
        return await g.ainvoke(
            {"request": "木星大红斑是什么", "user_id": "starforge"},
            {"configurable": {"thread_id": "single-e2e"}},
        )

    final = asyncio.run(go())
    # 专家拿到的是**原始请求**，不是规划器给的改写版「木星大红斑」—— 单意图走今天
    # 那条路径，一字不改（评测的 7 个单意图数据集全锁在这条路上）。
    assert seen == ["木星大红斑是什么"], seen
    assert final["answer"] == "研究员报告正文", final["answer"]   # 未经合成，逐字保留
    assert final["cursor"] == 0, final["cursor"]
