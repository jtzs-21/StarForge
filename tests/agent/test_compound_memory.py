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
