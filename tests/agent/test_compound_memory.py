"""复合请求的记忆检索三层：主图多路检索 → 总指挥切片 → 专家自主补搜。

这三层解决的是同一件事：**整句检索只命中其中一部分**。
- 第一层漏召回 → 第二层没料可切
- 第二层乱倒 → 上下文污染（把观星记录塞给查小行星数据的专家）
- 第三层是兜底：前两层都错了，专家还能自己查一次
"""

import asyncio
import inspect
import time

import pytest

import starforge.orchestration.agents as A
import starforge.orchestration.multiagent as MA
from starforge.tools import memory_tools as MT


# ── 第一层：Query 拆分 ────────────────────────────────────────────────────

def test_a_compound_request_is_split_into_its_parts():
    parts = MA._split_queries("看看今日天文图和小行星的数据")
    assert len(parts) == 2, parts
    assert "天文图" in parts[0] and "小行星" in parts[1], parts


def test_punctuation_and_connectors_also_split():
    parts = MA._split_queries("先查一下木星大红斑现在的尺寸，再据此算它在地球上的视直径")
    assert len(parts) == 2, parts
    assert "大红斑" in parts[0] and "视直径" in parts[1], parts


def test_a_single_intent_is_not_split():
    """`土星和木星有什么区别` 是**一个**意图里的两个词 —— 拆开只会两头都检索不到。"""
    q = "土星和木星有什么区别"
    assert MA._split_queries(q) == [q], MA._split_queries(q)


def test_short_fragments_never_become_queries():
    """拆不动的短句原样退回整句 —— 不会把「木星」这种碎片当成一路子查询。"""
    for q in ("木星", "土星：木星", "宇宙有多大"):
        assert MA._split_queries(q) == [q], (q, MA._split_queries(q))
    assert MA._split_queries("") == []
    assert MA._split_queries("   ") == []


# ── 第一层：多路并发检索 ──────────────────────────────────────────────────

def _hit(text, score=0.9, topic=""):
    return {"entity": {"text": text, "topic": topic, "semantic_score": score},
            "score": score}


@pytest.fixture
def _no_io(monkeypatch):
    """不连 Redis / Milvus。"""
    monkeypatch.setattr(MA, "qa_get", lambda *a, **kw: None)
    monkeypatch.setattr(MA, "qa_set", lambda *a, **kw: None)
    monkeypatch.setattr(MA, "semantic_get_stats",
                        lambda q, th=0.7: ("", {"candidates": 0, "best": None,
                                                "threshold": th, "hit": False,
                                                "embed_fail": False}))


def test_each_part_is_searched_and_memory_is_tagged_by_part(monkeypatch, _no_io):
    """两路各检索一次，拼出来的记忆**带来源标签** —— 总指挥才有东西可切。"""
    calls: list[str] = []

    def fake_search(query, **kw):
        calls.append(query)
        return [_hit(f"{query}的结果")]

    monkeypatch.setattr(MA, "search_research", fake_search)
    out = MA.load_memory_node(MA.AgentState(request="看看今日天文图和小行星的数据"))

    assert len(calls) == 2, calls
    assert "天文图" in calls[0] and "小行星" in calls[1], calls
    assert out["memory_text"].count("] ") == 2, out["memory_text"]
    assert "[看看今日天文图]" in out["memory_text"], out["memory_text"]
    assert out["memory_hits"] == 2, out["memory_hits"]


def test_the_same_memory_from_two_parts_is_kept_once(monkeypatch, _no_io):
    """两个子查询命中同一条记忆时只留一行 —— 否则总指挥会看到重复内容。"""
    monkeypatch.setattr(MA, "search_research", lambda q, **kw: [_hit("同一个结论")])

    out = MA.load_memory_node(MA.AgentState(request="看看今日天文图和小行星的数据"))

    assert out["memory_text"].count("同一个结论") == 1, out["memory_text"]
    assert out["memory_hits"] == 1, out["memory_hits"]


def test_the_parts_are_searched_concurrently(monkeypatch, _no_io):
    """两路各睡 0.25s：串行要 0.5s，所以总耗时必须明显更短。"""
    def slow(query, **kw):
        time.sleep(0.25)
        return [_hit(f"{query}的结果")]

    monkeypatch.setattr(MA, "search_research", slow)

    started = time.monotonic()
    MA.load_memory_node(MA.AgentState(request="看看今日天文图和小行星的数据"))
    elapsed = time.monotonic() - started

    assert elapsed < 0.42, f"两路是串行检索的（{elapsed:.2f}s ≈ 0.5s）"


def test_a_single_intent_still_makes_exactly_one_search(monkeypatch, _no_io):
    """单意图不能被拆、也不能多检索 —— 首字延迟不能因为这次改动变大。"""
    calls: list[str] = []
    monkeypatch.setattr(MA, "search_research",
                        lambda q, **kw: calls.append(q) or [_hit("一条记忆")])

    out = MA.load_memory_node(MA.AgentState(request="木星大红斑现在多大"))

    assert calls == ["木星大红斑现在多大"], calls
    assert out["memory_text"] == "- 一条记忆", out["memory_text"]   # 单路不带标签


def test_the_best_score_is_kept_across_parts(monkeypatch, _no_io):
    """`memory_high` 靠的是**最高**分，不能只看第一路的结果。"""
    def fake_search(query, **kw):
        return [_hit("弱相关", 0.4)] if "天文图" in query else [_hit("强相关", 0.95)]

    monkeypatch.setattr(MA, "search_research", fake_search)
    out = MA.load_memory_node(MA.AgentState(request="看看今日天文图和小行星的数据"))

    assert out["memory_high"] is True, out
    assert out["old_memory"] == "强相关", out["old_memory"]


# ── 第二层：总指挥切片 ────────────────────────────────────────────────────

def test_the_supervisor_is_told_to_slice_memory_per_part():
    """提示词必须说明「按标签对号入座、别把全量倒进每一部分」。"""
    prompt = MA._SUPERVISOR_PROMPT
    assert "按部分切片" in prompt, "缺切片规则，会把全量记忆倒进每个 context"
    assert "personal_memory_search" in prompt, "没告诉总指挥专家能自己补搜"


# ── 第三层：专家自主补搜 ──────────────────────────────────────────────────

def test_personal_memory_search_is_scoped_to_the_current_user(monkeypatch):
    seen: dict = {}

    def fake_search(query, **kw):
        seen.update(kw)
        seen["query"] = query
        return [_hit("用户只有 80mm 口径的望远镜", topic="设备")]

    monkeypatch.setattr(MT, "search_research", fake_search)

    async def go():
        token = MT.set_memory_user("u-42")
        try:
            return await MT.personal_memory_search.ainvoke({"query": "我的望远镜"})
        finally:
            MT.reset_memory_user(token)

    out = asyncio.run(go())

    assert seen["user_id"] == "u-42", f"个人记忆没按用户隔离: {seen}"
    assert "80mm" in out, out
    assert "设备" in out, out


def test_personal_memory_search_fails_closed_without_a_scope(monkeypatch):
    """拿不到用户范围时**宁可查不到**，也不能无范围地去读别人的记忆。"""
    called: list = []
    monkeypatch.setattr(MT, "search_research", lambda *a, **kw: called.append(1) or [])

    out = asyncio.run(MT.personal_memory_search.ainvoke({"query": "我的望远镜"}))

    assert out == "无相关记忆", out
    assert not called, "没有用户范围却真的去检索了"


def test_personal_memory_search_reports_nothing_found(monkeypatch):
    monkeypatch.setattr(MT, "search_research", lambda *a, **kw: [])

    async def go():
        token = MT.set_memory_user("u-1")
        try:
            return await MT.personal_memory_search.ainvoke({"query": "随便问点"})
        finally:
            MT.reset_memory_user(token)

    assert asyncio.run(go()) == "无相关记忆"


def test_every_answering_expert_can_search_personal_memory(monkeypatch):
    """主图漏召回、总指挥切错时，专家得能自救 —— 这五个会作答的都要有。"""
    monkeypatch.setattr(A, "_build_llm", lambda thinking=True: object())
    monkeypatch.setattr(A, "create_agent", lambda **kw: kw)

    for builder in (A.build_researcher, A.build_observer, A.build_data_researcher,
                    A.build_science_teacher, A.build_celebrity):
        kw = builder(middleware=[])
        names = {getattr(t, "name", "") for t in kw["tools"]}
        assert "personal_memory_search" in names, f"{builder.__name__} 缺兜底工具: {names}"


def test_the_memory_tool_is_async_so_it_keeps_the_user_scope():
    """同步工具会在**线程池**里执行，`ContextVar` 不会跟过去 → 永远查不到。

    这条钉的是实现形态，不是行为：改成同步的那一刻，用户范围就静默丢了。
    """
    assert inspect.iscoroutinefunction(MT.personal_memory_search.coroutine), \
        "personal_memory_search 必须是 async 工具，否则读不到用户范围"


def test_the_user_scope_survives_the_hop_into_an_expert_graph(monkeypatch):
    """`team_node` 设的范围要能穿过 `agent.ainvoke` 到达专家图内部。"""
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, StateGraph

    seen: dict = {}

    async def node(state):
        seen["user"] = MT._USER_SCOPE.get()
        return {"messages": [AIMessage(content="ok")]}

    g = StateGraph(MA.WorkerState)
    g.add_node("probe", node)
    g.add_edge(START, "probe")
    g.add_edge("probe", END)
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", g.compile(name="researcher"))

    async def go():
        token = MT.set_memory_user("u-7")
        try:
            return await MA._run_expert("researcher", "任务")
        finally:
            MT.reset_memory_user(token)

    assert asyncio.run(go()) == "ok"
    assert seen["user"] == "u-7", f"用户范围没进到专家图里: {seen}"


def test_an_empty_request_does_not_blow_up_the_search(monkeypatch, _no_io):
    """空请求进不了线程池（`max_workers=0` 会抛）—— 直接返回无记忆。"""
    called: list = []
    monkeypatch.setattr(MA, "search_research", lambda *a, **kw: called.append(1) or [])

    out = MA.load_memory_node(MA.AgentState(request=""))

    assert not called
    assert out["memory_hits"] == 0 and out["memory_text"] == ""


def test_question_marks_split_into_separate_queries():
    """"是什么？是谁发现的"本来就是两问，不拆开只会检索到前半句。"""
    parts = MA._split_queries("木星大红斑是什么？是谁发现的，介绍一下这位发现者")
    assert len(parts) == 3, parts
    assert parts[0] == "木星大红斑是什么", parts


# ── 记忆注入的"体积"与"记忆版"开关 ────────────────────────────────────────
# 实测教训：15 条大块记忆 = 19k 字符倒进总指挥的系统提示之后，它**一条都不往 context 里写**，
# 专家只能去联网。业界做法也是"只注入一小撮相关记忆"（mem0）+
# "常驻少量 core、其余按需查"（Letta）。所以这里钉住三件事：
# 注入的体积有上限、总指挥漏填时有兜底、记忆版不联网。

def test_the_supervisor_gets_the_memory_verbatim():
    """**原样注入，不压缩**：条目里的数值/细节是切片时要用的，压缩等于给半截。"""
    from langchain_core.messages import HumanMessage

    long = "\n".join(f"- 第{i}条：" + "长" * 300 for i in range(10))

    class _Req:
        def __init__(self):
            self.state = {"memory_text": long}
            self.messages = [HumanMessage(content="问句")]
            self.tools = []

        def override(self, **kw):
            return _Out(kw.get("messages", self.messages))

    class _Out:
        def __init__(self, messages):
            self.messages = messages

    out = MA._SupervisorContext()._rewrite(_Req())
    note = out.messages[0].content
    assert "第9条" in note, "后面的条目被截掉了"
    assert "…" not in note, f"内容被压缩了：{note[:120]!r}"


def test_a_single_long_memory_is_given_whole_by_the_fallback():
    """单条记忆就超过字符上限时，兜底也必须给出去 —— 返回空等于没有兜底。"""
    one = "- 一条很长的记忆：" + "详" * 5000
    assert MA._fallback_context(one) == one


class _Tool:
    def __init__(self, name):
        self.name = name


def _mem_request(memory_high: bool, tools):
    class _Req:
        def __init__(self):
            self.state = {"memory_high": memory_high, "memory_text": "- 一条记忆"}
            self.messages = []
            self.tools = tools

        def override(self, **kw):
            self.__dict__.update(kw)
            return self

    return _Req()


def test_the_memory_variant_keeps_every_tool():
    """记忆命中**不摘工具** —— 记忆是上下文，不是工具的替代品。

    实测踩过：问「周增十六是哪颗星」，库里有星官体系（命中）但没有具体答案，
    旧版摘掉搜索工具后专家只能回"我没有联网能力"。业界（Claude memory tool /
    mem0 / Letta）都保留全部工具，记忆够用就直接答、不够就联网。
    """
    ctx = MA._TeamContext(lambda state, memory: [], own_messages=False)
    out = ctx._rewrite(_mem_request(True, [_Tool("search_web"),
                                           _Tool("fetch_web_page"),
                                           _Tool("personal_memory_search")]))
    names = [t.name for t in out.tools]
    assert "search_web" in names, f"记忆版不该摘掉搜索: {names}"
    assert "personal_memory_search" in names, names
    assert len(names) == 3, f"应当保留全部工具: {names}"


def test_the_normal_variant_keeps_every_tool():
    ctx = MA._TeamContext(lambda state, memory: [], own_messages=False)
    out = ctx._rewrite(_mem_request(False, [_Tool("search_web"),
                                            _Tool("personal_memory_search")]))
    assert len(out.tools) == 2, out.tools


def _recording_worker(name, seen):
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, StateGraph

    async def node(state):
        seen.append(dict(state))
        return {"messages": [AIMessage(content="正文", name=name)]}

    g = StateGraph(MA.WorkerState)
    g.add_node(name, node)
    g.add_edge(START, name)
    g.add_edge(name, END)
    return g.compile(name=name)


def test_an_empty_context_is_filled_from_the_memory_slice(monkeypatch):
    """总指挥漏填 `context` 时兜底补几条 —— 否则 150 条记忆一条到不了专家手里。"""
    seen: list = []
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _recording_worker("researcher", seen))
    mode = MA._MEMORY_MODE.set(True)
    sliced = MA._MEMORY_SLICE.set("- 甲条\n- 乙条\n- 丙条\n- 丁条")
    try:
        asyncio.run(MA._run_expert("researcher", "木星大红斑是什么", ""))
    finally:
        MA._MEMORY_SLICE.reset(sliced)
        MA._MEMORY_MODE.reset(mode)

    ctx = seen[0].get("memory_text") or ""
    assert ctx.startswith("- 甲条"), f"没兜底：{ctx!r}"
    assert ctx.count("\n") <= MA._FALLBACK_ITEMS - 1, f"兜底给多了：{ctx!r}"
    assert seen[0].get("memory_high") is True, "兜底之后要开记忆版（不联网）"


def test_no_memory_mode_means_no_context_and_tools_stay(monkeypatch):
    """`memory_high=False`（时效题/弱命中）时不能兜底、更不能摘掉联网工具。"""
    seen: list = []
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _recording_worker("researcher", seen))
    mode = MA._MEMORY_MODE.set(False)
    sliced = MA._MEMORY_SLICE.set("- 甲条")
    try:
        asyncio.run(MA._run_expert("researcher", "木星大红斑最新消息", ""))
    finally:
        MA._MEMORY_SLICE.reset(sliced)
        MA._MEMORY_MODE.reset(mode)

    assert not (seen[0].get("memory_text") or ""), seen[0].get("memory_text")
    assert seen[0].get("memory_high") is False


# ── 语义缓存复用：别把上一个问题的标签带过来 ──────────────────────────────

def test_stale_tags_are_dropped_when_the_cache_reuses_another_question():
    """问"有多大"复用了"是什么"的缓存块 —— 里面的 `[子查询]` 标签已不成立。"""
    text = "- [先查一下大红斑尺寸] 大红斑约 1.4 万公里\n- [小行星] 灶神星"

    out = MA._drop_stale_tags(text, "木星大红斑现在多大", "木星大红斑是什么")

    assert "[" not in out, f"标签没抹掉: {out!r}"
    assert "大红斑约 1.4 万公里" in out and "灶神星" in out


def test_tags_survive_when_the_cached_question_is_the_same():
    text = "- [小行星] 灶神星"
    assert MA._drop_stale_tags(text, "同一句", "同一句") == text


def test_old_cache_entries_without_a_query_lose_their_tags():
    """老缓存没有 `query` 字段，宁可当成"别人的块"处理。"""
    assert "[" not in MA._drop_stale_tags("- [某子查询] 某条目", None, "新问题")


# ── 记忆沉淀：命中就不沉淀、复合题按部分各定各的主题 ──────────────────────
# 实测踩到的两个问题（问「木星大红斑是什么？费米悖论指的是什么」）：
#   1. memory_high=True 却照样沉淀 —— 跳过判据是 `_use_memory_agent`（要求单部分），
#      复合题 `_is_loop=True` 就绕过了这道闸
#   2. 两部分被塞进一个主题「木星大红斑（GRS）研究报告」—— mem0 把这叫
#      first-topic dominance，对策是**每个话题分别提取**

class _State(dict):
    """沉淀 worker 收到的是 `state.model_dump()`，就是个 dict。"""
    pass


def test_single_part_memory_hit_skips_persisting(monkeypatch):
    """单部分命中 → 整轮跳过（产品约定：走记忆命中的回答不再沉淀）。"""
    called: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent", lambda *a, **kw: called.append(a))
    monkeypatch.setattr(MA, "_already_remembered", lambda seg, uid: True)

    MA._memory_creator_worker({"memory_high": True, "answer": "答案",
                               "subtasks": [{"request": "甲"}], "subtask_answers": ["甲答"]})
    MA._memory_updater_worker({"memory_high": True, "answer": "答案", "topic": "T"})

    assert not called, f"记忆命中了却还沉淀: {called}"


def test_compound_only_persists_the_parts_not_yet_remembered(monkeypatch):
    """复合题一命中一不命中：命中的跳过、没命中的（联网查来的）必须存。

    mem0 逐条 AUDN 就是这么分的（命中的 Noop、新的 Add）—— 一刀切跳过会把
    联网得来的新知识一起丢掉。
    """
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))
    monkeypatch.setattr(MA, "_already_remembered",
                        lambda task, uid: "大红斑" in task)   # 只有大红斑那部分命中

    MA._memory_creator_worker({
        "memory_high": True,          # 整轮最高分命中（因为大红斑那部分命中）
        "answer": "整篇", "user_id": "u1",
        "subtasks": [{"request": "木星大红斑是什么"},
                     {"request": "TRAPPIST-1e 的轨道周期是多少"}],
        "subtask_answers": ["# 木星大红斑\n大红斑是反气旋……",
                            "# TRAPPIST-1e\n轨道周期约 6 天……"],
    })

    assert len(seen) == 1, f"只该存没命中那部分: {seen}"
    assert "TRAPPIST" in seen[0] or "轨道周期" in seen[0], seen[0]


def test_compound_persists_each_part_under_its_own_topic(monkeypatch):
    """复合题按部分分别沉淀，各定各的主题 —— 不能整篇塞一个桶。"""
    seen: list = []

    def fake_run(agent, instruction, topic, answer, **kw):
        seen.append({"topic": topic, "answer": answer[:20]})

    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent", fake_run)
    monkeypatch.setattr(MA, "_already_remembered", lambda task, uid: False)

    MA._memory_creator_worker({
        "memory_high": False, "answer": "整篇合成答案",
        "topic": "木星大红斑与费米悖论",        # 整题的主题，不该用它
        "subtasks": [{"request": "木星大红斑是什么"},
                     {"request": "费米悖论指的是什么"}],
        "subtask_answers": ["# 木星大红斑\n大红斑是反气旋风暴……",
                            "# 费米悖论\n费米悖论是关于外星文明的……"],
    })

    assert len(seen) == 2, f"该按 2 个部分分别沉淀: {seen}"
    assert seen[0]["topic"] == "木星大红斑", seen[0]
    assert seen[1]["topic"] == "费米悖论", seen[1]
    assert all("木星大红斑与费米悖论" != s["topic"] for s in seen), "整题主题不该出现"


def test_single_part_still_uses_the_decided_topic(monkeypatch):
    """单部分不受影响：仍用 memory_postprocess 定下的主题。"""
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))

    MA._memory_creator_worker({"memory_high": False, "answer": "答案", "topic": "既定主题",
                               "subtasks": [{"request": "甲"}], "subtask_answers": ["甲答"]})

    assert seen == ["既定主题"], seen


def test_compound_update_falls_back_to_per_part_creation(monkeypatch):
    """复合题走 update 时也按部分各定各的主题 —— 整篇旧记忆不该塞给每个部分。"""
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))
    monkeypatch.setattr(MA, "_already_remembered", lambda task, uid: False)

    MA._memory_updater_worker({
        "memory_high": False, "answer": "整篇", "old_memory": "整篇旧记忆",
        "old_topic": "旧主题",
        "subtasks": [{"request": "甲问题"}, {"request": "乙问题"}],
        "subtask_answers": ["# 甲\n甲的内容", "# 乙\n乙的内容"],
    })

    assert len(seen) == 2, seen
    assert "旧主题" not in seen, f"复合题不该沿用整题旧主题: {seen}"


def test_single_part_with_mixed_coverage_still_persists(monkeypatch):
    """单部分但一句里「前半命中、后半联网查」→ 必须沉淀，不能一刀切跳过。

    实测「木星大红斑是什么？TRAPPIST-1e 的轨道周期是多少？」：总指挥没拆成两部分
    （subtasks=1），大红斑命中就把整轮判成 memory_high，TRAPPIST-1e 的新知识被丢。
    """
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))
    monkeypatch.setattr(MA, "_already_remembered",
                        lambda seg, uid: "大红斑" in seg)   # 只有大红斑那段命中

    MA._memory_creator_worker({
        "memory_high": True,          # 整轮最高分命中
        "answer": "整篇", "user_id": "u1",
        "request": "木星大红斑是什么？TRAPPIST-1e 的轨道周期是多少？",
        "subtasks": [{"request": "木星大红斑是什么？TRAPPIST-1e 的轨道周期是多少？"}],
        "subtask_answers": ["整篇"],
    })

    assert len(seen) == 1, f"有没命中的段就必须沉淀: {seen}"


def test_single_part_fully_remembered_still_skips(monkeypatch):
    """单部分、每一段库里都有 → 整轮跳过（不重复沉淀）。"""
    called: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent", lambda *a, **kw: called.append(a))
    monkeypatch.setattr(MA, "_already_remembered", lambda seg, uid: True)

    MA._memory_creator_worker({
        "memory_high": True, "answer": "整篇", "user_id": "u1",
        "request": "木星大红斑是什么",
        "subtasks": [{"request": "木星大红斑是什么"}], "subtask_answers": ["整篇"],
    })

    assert not called, f"各段都命中却还沉淀: {called}"


def test_lexical_only_hits_do_not_count_as_remembered(monkeypatch):
    """纯词面命中（cos=None）**不算**"已记忆" —— 它只是词面巧合。

    实测「WASP-76b 的铁雨是怎么被发现的」会命中「戴森球是应当看得见的…」
    （cos=None、内容无关）。用 bool(hits) 判定会把新知识误判成已记忆、不沉淀。
    """
    monkeypatch.setattr(MA, "search_research", lambda *a, **kw: [
        {"entity": {"text": "戴森球是应当看得见的…", "semantic_score": None}, "score": 0.0},
    ])
    assert MA._already_remembered("WASP-76b 的铁雨", "u1") is False


def test_dense_hits_above_threshold_count_as_remembered(monkeypatch):
    monkeypatch.setattr(MA, "search_research", lambda *a, **kw: [
        {"entity": {"text": "TRAPPIST-1e 轨道周期约 6 天", "semantic_score": 0.84}, "score": 0.84},
    ])
    assert MA._already_remembered("TRAPPIST-1e 轨道周期", "u1") is True
