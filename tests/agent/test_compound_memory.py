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
from starforge.orchestration.runcontext import TeamContext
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

def _ask_personal_memory(user_id: str, monkeypatch):
    """真跑一次 agent，让框架把 `runtime.context` 注入工具 —— 这才是契约本身。"""
    from langchain.agents import create_agent
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class _Scripted(BaseChatModel):
        script: list = []
        idx: int = 0

        @property
        def _llm_type(self):
            return "scripted"

        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, m, stop=None, run_manager=None, **kw):
            msg = self.script[min(self.idx, len(self.script) - 1)]
            self.idx += 1
            return ChatResult(generations=[ChatGeneration(message=msg)])

        async def _agenerate(self, m, stop=None, run_manager=None, **kw):
            return self._generate(m)

    agent = create_agent(
        model=_Scripted(script=[
            AIMessage(content="", tool_calls=[
                {"name": "personal_memory_search", "args": {"query": "我的望远镜"}, "id": "c1"}]),
            AIMessage(content="done"),
        ]),
        tools=[MT.personal_memory_search],
        context_schema=TeamContext,
    )
    out = asyncio.run(agent.ainvoke(
        {"messages": [{"role": "user", "content": "我的望远镜"}]},
        context=TeamContext(user_id=user_id),
    ))
    return next((m.content for m in out["messages"] if getattr(m, "type", "") == "tool"), "")


def test_personal_memory_search_is_scoped_to_the_current_user(monkeypatch):
    seen: dict = {}

    def fake_search(query, **kw):
        seen.update(kw)
        seen["query"] = query
        return [_hit("用户只有 80mm 口径的望远镜", topic="设备")]

    monkeypatch.setattr(MT, "search_research", fake_search)

    out = _ask_personal_memory("u-42", monkeypatch)

    assert seen["user_id"] == "u-42", f"个人记忆没按用户隔离: {seen}"
    assert "80mm" in out, out
    assert "设备" in out, out


def test_personal_memory_search_fails_closed_without_a_scope(monkeypatch):
    """拿不到用户范围时**宁可查不到**，也不能无范围地去读别人的记忆。"""
    called: list = []
    monkeypatch.setattr(MT, "search_research", lambda *a, **kw: called.append(1) or [])

    out = _ask_personal_memory("", monkeypatch)

    assert out == "无相关记忆", out
    assert not called, "没有用户范围却真的去检索了"


def test_personal_memory_search_reports_nothing_found(monkeypatch):
    monkeypatch.setattr(MT, "search_research", lambda *a, **kw: [])
    assert _ask_personal_memory("u-1", monkeypatch) == "无相关记忆"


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
    """用户范围靠 `context=` 走，不靠 contextvar：`_run_expert` 必须把它传下去。"""
    seen: dict = {}

    class _ProbeAgent:
        """拿到什么 context 就记下来（只测接线，不跑真 agent）。"""

        async def ainvoke(self, _input, context=None, **_kw):
            seen["user"] = getattr(context, "user_id", None)
            return {"messages": [type("M", (), {"content": "ok",
                                                "name": ""})()]}

    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _ProbeAgent())

    ctx = TeamContext(user_id="u-7", memory_slice="")
    out = asyncio.run(MA._run_expert("researcher", "任务", ctx=ctx))

    assert out == "ok", out
    assert seen["user"] == "u-7", f"用户范围没进到专家图里: {seen}"


def test_every_worker_agent_declares_the_team_context_schema():
    """专家图的 `context_schema` 必须是 `TeamContext`，否则 `context=` 传不进去。"""
    for name, agent in MA._TEAM_WORKERS.items():
        schema = getattr(agent, "context_schema", None) or getattr(
            getattr(agent, "builder", None), "context_schema", None)
        assert schema is TeamContext, f"{name} 没声明 context_schema: {schema!r}"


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
    ctx = MA.TeamContext(memory_mode=True,
                         memory_slice="- 甲条\n- 乙条\n- 丙条\n- 丁条")
    asyncio.run(MA._run_expert("researcher", "木星大红斑是什么", "", ctx))

    got = seen[0].get("memory_text") or ""
    assert got.startswith("- 甲条"), f"没兜底：{got!r}"
    assert got.count("\n") <= MA._FALLBACK_ITEMS - 1, f"兜底给多了：{got!r}"
    assert seen[0].get("memory_high") is True, "兜底之后要开记忆版（不联网）"


def test_no_memory_mode_still_passes_context_but_keeps_tools(monkeypatch):
    """`memory_high=False`（时效题/弱命中）时：背景照给，但**不开记忆版**。

    这两件事以前被绑在一起（不兜底 + 不开记忆版），结果是记忆没命中的题里，
    总指挥一留空，专家就彻底没有背景 —— 记了白记。现在分开：
      - `context` 是**背景**，任何题都该给（问了"最新消息"，上一轮结论也是资料）
      - `memory_high` 只决定用哪套提示词；False = 必须先联网查证，工具原样保留
    """
    seen: list = []
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _recording_worker("researcher", seen))
    ctx = MA.TeamContext(memory_mode=False, memory_slice="- 甲条")
    asyncio.run(MA._run_expert("researcher", "木星大红斑最新消息", "", ctx))

    assert (seen[0].get("memory_text") or "").startswith("- 甲条"), seen[0].get("memory_text")
    assert seen[0].get("memory_high") is False, "弱命中不许开记忆版（会逼专家不联网）"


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


# ── 记忆沉淀：命中且没联网才不沉淀，联网过就存 ────────────────────────────
# 产品规则（用户拍板）：**只要调用了上网的工具就要沉淀**；只有"命中记忆 且
# 没有联网"才不沉淀。判据看**运行时事实**（专家实际调过哪些工具），
# 不看"记忆够不够覆盖" —— 后者是相似度信号，不是覆盖度。

def test_memory_hit_without_web_still_skips(monkeypatch):
    """命中记忆 + 没联网 → 不沉淀。"""
    called: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent", lambda *a, **kw: called.append(a))

    MA._memory_creator_worker({"memory_high": True, "answer": "答案",
                               "used_tools": ["personal_memory_search"],   # 只查了记忆
                               "subtasks": [{"request": "甲"}], "subtask_answers": ["甲答"]})
    MA._memory_updater_worker({"memory_high": True, "answer": "答案", "topic": "T",
                               "used_tools": []})

    assert not called, f"命中且没联网却还沉淀: {called}"


def test_memory_hit_but_went_online_persists(monkeypatch):
    """命中记忆 + **联网查过** → 必须沉淀（新知识来自检索）。"""
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))

    MA._memory_creator_worker({"memory_high": True, "answer": "答案", "topic": "既定主题",
                               "used_tools": ["search_web"],               # 联网了
                               "subtasks": [{"request": "甲"}], "subtask_answers": ["甲答"]})

    assert seen == ["既定主题"], f"联网了就必须沉淀: {seen}"


def test_fetch_also_counts_as_going_online(monkeypatch):
    """fetch_web_page 也算联网（用户给网址抓原文）。"""
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))

    MA._memory_creator_worker({"memory_high": True, "answer": "答案", "topic": "T",
                               "used_tools": ["fetch_web_page"],
                               "subtasks": [{"request": "甲"}], "subtask_answers": ["甲答"]})

    assert seen, "fetch 过也要沉淀"


def test_local_tools_do_not_count_as_online(monkeypatch):
    """observe_sky / nasa_* 是本地或自家 API，不算联网 —— 命中记忆时不因此沉淀。"""
    called: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent", lambda *a, **kw: called.append(a))

    MA._memory_creator_worker({"memory_high": True, "answer": "答案",
                               "used_tools": ["observe_sky", "nasa_apod"],
                               "subtasks": [{"request": "甲"}], "subtask_answers": ["甲答"]})

    assert not called, f"本地工具不该触发沉淀: {called}"


def test_no_memory_hit_persists_regardless(monkeypatch):
    """没命中记忆 → 沉不沉淀交给 LLM 决策，worker 不拦。"""
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))

    MA._memory_creator_worker({"memory_high": False, "answer": "答案", "topic": "T",
                               "used_tools": [],
                               "subtasks": [{"request": "甲"}], "subtask_answers": ["甲答"]})

    assert seen == ["T"], seen


def test_compound_persists_each_part_under_its_own_topic(monkeypatch):
    """复合题按部分分别沉淀，各定各的主题 —— 不能整篇塞一个桶。"""
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))
    monkeypatch.setattr(MA, "_already_remembered", lambda *a: False) if hasattr(MA, "_already_remembered") else None

    MA._memory_creator_worker({
        "memory_high": False, "answer": "整篇合成答案", "used_tools": ["search_web"],
        "topic": "木星大红斑与费米悖论",
        "subtasks": [{"request": "木星大红斑是什么"},
                     {"request": "费米悖论指的是什么"}],
        "subtask_answers": ["# 木星大红斑\n大红斑是反气旋风暴……",
                            "# 费米悖论\n费米悖论是关于外星文明的……"],
    })

    assert len(seen) == 2, f"该按 2 个部分分别沉淀: {seen}"
    assert seen[0] == "木星大红斑", seen[0]
    assert seen[1] == "费米悖论", seen[1]


def test_compound_update_falls_back_to_per_part_creation(monkeypatch):
    """复合题走 update 时也按部分各定各的主题。"""
    seen: list = []
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(MA, "_run_memory_agent",
                        lambda a, i, topic, ans, **kw: seen.append(topic))

    MA._memory_updater_worker({
        "memory_high": False, "answer": "整篇", "used_tools": ["search_web"],
        "old_memory": "整篇旧记忆", "old_topic": "旧主题",
        "subtasks": [{"request": "甲问题"}, {"request": "乙问题"}],
        "subtask_answers": ["# 甲\n甲的内容", "# 乙\n乙的内容"],
    })

    assert len(seen) == 2, seen
    assert "旧主题" not in seen, f"复合题不该沿用整题旧主题: {seen}"


# ── 运行上下文：走真正的交接工具，而不是直接调 `_run_expert` ────────────────

class _ScriptedChat:
    """按脚本回消息的假模型（第一条带 tool_call，第二条收尾）。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def _next(self):
        msg = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return msg

    def invoke(self, messages, **kwargs):
        return self._next()

    async def ainvoke(self, messages, **kwargs):
        return self._next()


def test_the_handoff_tool_reads_the_run_context(monkeypatch):
    """`context=` 真的能穿过 `transfer_to_*` 工具传到专家 —— 这是换掉 contextvars 的判据。"""
    from langchain_core.messages import AIMessage

    seen: list = []
    monkeypatch.setitem(MA._TEAM_WORKERS, "researcher", _recording_worker("researcher", seen))
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _ScriptedChat([
        AIMessage(content="", tool_calls=[{
            "name": "transfer_to_researcher", "args": {"task": "看大红斑"}, "id": "c1"}]),
        AIMessage(content="已完成。"),
    ]))
    monkeypatch.setattr(MA, "_team_graph", MA._build_team_graph())

    state = MA.AgentState(request="大红斑多大", memory_text="- 甲条\n- 乙条")
    out = asyncio.run(MA.team_node(state, {"configurable": {"thread_id": "t"}}))

    got = (seen[0].get("memory_text") or "")
    assert got.startswith("- 甲条"), f"运行上下文没穿过工具: {got!r}"
    assert out["subtask_answers"] == ["正文"], out["subtask_answers"]
