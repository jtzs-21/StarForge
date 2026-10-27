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
    assert "memory`" in prompt or "memory " in prompt, "没告诉总指挥专家能自己查记忆库"


# ── 第三层：专家自主补搜（Claude memory tool 的形状）─────────────────────
# 我们把"记忆"做成一个**只读工具**：list（ls 主题）/ search（语义检索）/ view（读主题）。
# 与 Claude 的差别只有两处：存储是 Milvus 而不是文件目录；我们多一个向量检索
# （Claude 那套没有 search，靠模型自己 grep 文件）。

def _run(coro):
    """在"已登录"的上下文里跑工具 —— 工具是 fail-closed 的，没有用户范围就查不到。"""
    async def go():
        token = MT.set_memory_user("u-1")
        try:
            return await coro
        finally:
            MT.reset_memory_user(token)
    return asyncio.run(go())


def test_memory_list_maps_topics_to_a_ls_listing(monkeypatch):
    monkeypatch.setattr(MT, "list_topics", lambda **kw: [
        {"topic": "木星大红斑", "count": 136}, {"topic": "灶神星", "count": 46}])

    out = _run(MT.memory.ainvoke({"command": "list"}))

    assert "木星大红斑" in out and "136 条" in out, out
    assert "灶神星" in out, out


def test_memory_list_is_capped_and_says_how_many_are_left(monkeypatch):
    monkeypatch.setattr(MT, "list_topics", lambda **kw: [
        {"topic": f"主题{i}", "count": 1} for i in range(50)])

    out = _run(MT.memory.ainvoke({"command": "list"}))

    assert "共 50 个主题" in out, "截断后要告诉模型还有多少"
    assert out.count("主题") <= MT._LIST_CAP + 2, out


def test_memory_view_reads_one_topic(monkeypatch):
    monkeypatch.setattr(MT, "list_by_topic", lambda topic, limit, uid: {
        "memories": [{"text": "大红斑约 1.4 万公里宽"}], "sources": ["https://a"]})

    out = _run(MT.memory.ainvoke({"command": "view", "path": "木星大红斑"}))

    assert "1.4 万公里" in out and "https://a" in out, out


def test_memory_view_without_a_topic_tells_the_model_what_to_do():
    out = _run(MT.memory.ainvoke({"command": "view"}))
    assert "list" in out, out


def test_memory_search_is_the_main_path(monkeypatch):
    seen: dict = {}

    def fake_search(query, **kw):
        seen.update(kw)
        seen["query"] = query
        return [_hit("用户只有 80mm 口径的望远镜", topic="设备")]

    monkeypatch.setattr(MT, "search_research", fake_search)
    out = _run(MT.memory.ainvoke({"command": "search", "query": "我的望远镜"}))

    assert seen["query"] == "我的望远镜"
    assert "80mm" in out and "设备" in out, out


def test_memory_is_scoped_to_the_current_user(monkeypatch):
    seen: dict = {}

    def fake_search(query, **kw):
        seen.update(kw)
        return [_hit("某条记忆")]

    monkeypatch.setattr(MT, "search_research", fake_search)

    async def go():
        token = MT.set_memory_user("u-42")
        try:
            return await MT.memory.ainvoke({"command": "search", "query": "任意"})
        finally:
            MT.reset_memory_user(token)

    _run(go())
    assert seen["user_id"] == "u-42", f"记忆没按用户隔离: {seen}"


def test_memory_fails_closed_without_a_scope(monkeypatch):
    called: list = []
    monkeypatch.setattr(MT, "search_research", lambda *a, **kw: called.append(1) or [])

    out = asyncio.run(MT.memory.ainvoke({"command": "search", "query": "任意"}))

    assert out == "无相关记忆", out
    assert not called, "没有用户范围却真的去检索了"


def test_memory_rejects_an_unknown_command():
    assert "只支持" in _run(MT.memory.ainvoke({"command": "乱写", "query": "x"}))


def test_the_memory_tool_is_async_so_it_keeps_the_user_scope():
    """同步工具会在**线程池**里执行，`ContextVar` 不会跟过去 → 永远读不到用户范围。"""
    assert inspect.iscoroutinefunction(MT.memory.coroutine), \
        "memory 必须是 async 工具，否则读不到用户范围"


def test_every_answering_expert_can_read_memory(monkeypatch):
    """主图漏召回、总指挥切错时，专家得能自己去库里查。"""
    monkeypatch.setattr(A, "_build_llm", lambda thinking=True: object())
    monkeypatch.setattr(A, "create_agent", lambda **kw: kw)

    for builder in (A.build_researcher, A.build_observer, A.build_data_researcher,
                    A.build_science_teacher, A.build_celebrity):
        kw = builder(middleware=[])
        names = {getattr(t, "name", "") for t in kw["tools"]}
        assert "memory" in names, f"{builder.__name__} 缺记忆工具: {names}"


# ── 记忆注入的"体积"与"记忆版"开关 ────────────────────────────────────────
# 实测教训：15 条大块记忆 = 19k 字符倒进总指挥的系统提示之后，它**一条都不往 context 里写**，
# 专家只能去联网。业界做法也是"只注入一小撮相关记忆"（mem0）+
# "常驻少量 core、其余按需查"（Letta）。所以这里钉住三件事：
# 注入的体积有上限、总指挥漏填时有兜底、记忆版不联网。

def test_the_supervisor_gets_the_memory_verbatim():
    """**原样注入，不压缩**：条目里的数值/细节是切片时要用的，压缩就等于给半截。"""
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
    note = out.messages[0].content if len(out.messages) > 1 else out.messages[0].content
    assert "第9条" in note, "后面的条目被截掉了"
    assert "…" not in note.replace("……", ""), f"内容被压缩了：{note[:120]!r}"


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


def test_the_memory_variant_drops_web_tools_but_keeps_memory_search():
    """记忆版不联网，但要能自己往下捞 —— 只摘联网工具，不摘记忆工具。"""
    ctx = MA._TeamContext(lambda state, memory: [], own_messages=False)
    out = ctx._rewrite(_mem_request(True, [_Tool("search_web"),
                                           _Tool("fetch_web_page"),
                                           _Tool("memory")]))
    assert [t.name for t in out.tools] == ["memory"], out.tools


def test_the_normal_variant_keeps_every_tool():
    ctx = MA._TeamContext(lambda state, memory: [], own_messages=False)
    out = ctx._rewrite(_mem_request(False, [_Tool("search_web"),
                                            _Tool("memory")]))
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
