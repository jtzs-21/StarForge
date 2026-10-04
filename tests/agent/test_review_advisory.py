"""评审只出建议，不打回研究员（research/teach/person 三条路由）。

重跑会带来两个问题：研究员每轮重新联网，用户等待成倍增长；stream_mode="messages"
流的是每次 LLM 调用的 token，被否决那一轮的正文已发出且收不回，前端会把多轮回答
串进同一气泡。reviewer 只写 review_pass/review_comment 后直连 memory_postprocess，
本测试锁定该行为，防止重跑循环被无意中改回来。
"""
import asyncio
from typing import TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from starforge.orchestration.multiagent import AgentState, reviewer_node


class _State(TypedDict):
    request: str
    user_id: str
    answer: str
    review_pass: bool
    review_comment: str
    conversation: list[str]


def _fake_researcher(state):
    """研究员须内部调 LLM：stream_mode="messages" 只捕获 LLM 的 token，纯 return dict 的节点不出字，端到端断言会假通过。"""
    inner = StateGraph(dict)
    inner.add_node("llm", lambda s: {"messages": [AIMessage(content="研究报告正文。" * 6)]})
    inner.add_edge(START, "llm")
    inner.add_edge("llm", END)
    r = inner.compile().invoke({"messages": []})
    return {"answer": r["messages"][-1].content}


def test_reviewer_outputs_pass_only(monkeypatch):
    """reviewer_node 不得再返回 retry_count（字段已从 AgentState 移除）。"""
    class _FakeReviewLLM:
        async def ainvoke(self, _prompt):
            return AIMessage(content='{"pass": true, "comment": ""}')

    # 只验返回字段契约；模型和历法服务都替换成假对象，保持单元测试离线。
    monkeypatch.setattr(
        "starforge.orchestration.multiagent._build_llm",
        lambda **_kwargs: _FakeReviewLLM(),
    )
    monkeypatch.setattr(
        "starforge.orchestration.multiagent._today_text",
        lambda: "",
    )
    state = AgentState(answer="木星大红斑是一次持续数百年的巨型反气旋风暴，"
                              "由哈勃与朱诺号观测证实，详见 NASA 与 ESA 公报。")
    out = asyncio.run(reviewer_node(state))
    assert "retry_count" not in out, "reviewer 不应再操作 retry_count"
    assert set(out) == {"review_pass", "review_comment"}, \
        f"reviewer 只应产出 review_pass/review_comment，实际 {set(out)}"

def test_review_comment_not_baked_into_answer():
    """评审意见必须与 answer 分离：记忆沉淀（memory_postprocess）与 eval judge 都从
    answer 取内容，拼进去它就会作为"研究结论"进长期记忆、并被计入评分。
    """
    seen = {}

    def memory_postprocess(state):
        seen["answer"] = state["answer"]   # 记录沉淀时实际看到的 answer
        return {"conversation": []}

    g = StateGraph(_State)
    g.add_node("researcher", lambda s: {"answer": "纯研究回答"})
    g.add_node("reviewer", lambda s: {"review_pass": False, "review_comment": "建议补充来源"})
    g.add_node("memory_postprocess", memory_postprocess)
    g.add_edge(START, "researcher")
    g.add_edge("researcher", "reviewer")
    g.add_edge("reviewer", "memory_postprocess")
    g.add_edge("memory_postprocess", END)

    asyncio.run(g.compile().ainvoke({"request": "q", "user_id": "u", "answer": "",
                                     "review_pass": False, "review_comment": "",
                                     "conversation": []}))
    assert seen["answer"] == "纯研究回答", f"answer 被评语污染: {seen['answer']}"


def test_review_suffix_appended_only_when_failed():
    """仅评审未通过时附加建议；通过则一个字都不加。"""
    from starforge.orchestration.multiagent import format_review, review_suffix

    assert review_suffix("建议补充来源", passed=False).strip() != ""
    assert review_suffix("建议补充来源", passed=True) == "", "通过时不应附加评语"
    assert review_suffix("", passed=False) == "", "无评语时不应附加"
    assert review_suffix("  ", passed=False) == "", "空白评语不应附加"

    assert format_review("正文", "建议补充来源", passed=True) == "正文", "通过时不得改动回答"
    out = format_review("正文", "建议补充来源", passed=False)
    assert out.startswith("正文") and "建议补充来源" in out


def _build_review_graph(checkpointer, passed: bool):
    def reviewer(state):
        return ({"review_pass": True, "review_comment": "内容充分，来源可靠"} if passed
                else {"review_pass": False, "review_comment": "建议补充来源"})

    g = StateGraph(_State)
    g.add_node("researcher", _fake_researcher)
    g.add_node("reviewer", reviewer)
    g.add_node("memory_postprocess", lambda s: {"conversation": []})
    g.add_edge(START, "researcher")
    g.add_edge("researcher", "reviewer")
    g.add_edge("reviewer", "memory_postprocess")
    g.add_edge("memory_postprocess", END)
    return g.compile(checkpointer=checkpointer)


async def _async_saver():
    """生产同款 checkpointer。同步 InMemorySaver 会掩盖真实 bug：用同步 get_state()
    读 AsyncRedisSaver 会抛 InvalidStateError 并被静默吞掉，评语在生产环境丢失。"""
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    from starforge.config import settings

    cp = AsyncRedisSaver(redis_url=settings.redis_url)
    await cp.setup()
    return cp


def test_trailing_delta_only_when_review_failed():
    """端到端（生产同款 AsyncRedisSaver）：未通过→附加建议；通过→尾巴干净。全部用例
    必须同在一个事件循环内 —— AsyncRedisSaver 的连接绑定首次使用的 loop，跨
    asyncio.run 复用会报 'Event loop is closed'。
    """
    from starforge.orchestration.multiagent import stream_answer

    async def run_case(cp, passed: bool, tag: str) -> str:
        g = _build_review_graph(cp, passed)
        acc = ""
        async for ev in stream_answer("测试问题", thread_id=f"u:{tag}", graph=g):
            if ev.get("delta"):
                acc += ev["delta"]
        return acc

    async def main():
        try:
            cp = await _async_saver()
        except Exception as exc:
            import pytest
            pytest.skip(f"Redis 不可用，跳过生产路径测试: {exc}")
        try:
            return (await run_case(cp, False, "t-fail"),
                    await run_case(cp, True, "t-pass"))
        finally:
            # **必须清掉**。这里用的是**真的** Redis saver（为了测生产路径），
            # 不清理的话每跑一次 pytest 就往生产库多写约 164 个检查点键、永不回收 ——
            # 2026-09-20 排查 Redis 时清掉的那 2.5 万个"测试残留"，源头就是这里
            # 和同类的几个测试。会话 id 是 `u:<tag>`，与 run_case 里传的一致。
            for tag in ("t-fail", "t-pass"):
                try:
                    await cp.adelete_thread(f"u:{tag}")
                except Exception:
                    pass          # 清理失败不该让测试变红

    failed, ok = asyncio.run(main())

    assert "研究报告正文" in failed, f"正文未流出（测试图不真实？）: {failed[:60]}"
    assert "评审建议" in failed and "建议补充来源" in failed, f"未通过却无建议: {failed[-80:]}"
    assert "评审建议" not in ok, f"通过却附加了建议: {ok[-80:]}"
    assert "内容充分，来源可靠" not in ok, "通过却泄露了评语"


def test_reroute_does_not_loop_back_to_researcher():
    """接线层面的核心断言：研究员在一次请求内只被调用一次。用假图复刻真实接线
    （researcher → reviewer → memory_postprocess），若仍有「打回」路径，researcher
    会被调用多次。
    """
    calls = {"researcher": 0}

    def researcher(state):
        calls["researcher"] += 1
        return {"answer": "研究回答"}

    def reviewer(state):
        # 强制未通过——旧实现下这会触发打回重跑
        return {"review_pass": False}

    g = StateGraph(_State)
    g.add_node("researcher", researcher)
    g.add_node("reviewer", reviewer)
    g.add_node("memory_postprocess", lambda s: {"answer": s["answer"], "conversation": []})
    g.add_edge(START, "researcher")
    g.add_edge("researcher", "reviewer")
    g.add_edge("reviewer", "memory_postprocess")   # 与生产接线一致：直连，无重跑
    g.add_edge("memory_postprocess", END)

    asyncio.run(g.compile().ainvoke({"request": "q", "user_id": "u", "answer": "",
                                     "review_pass": False, "conversation": []}))
    assert calls["researcher"] == 1, f"研究员被调用了 {calls['researcher']} 次，说明重跑仍在"


async def _assert_edges():
    """尾部接线断言：组装完只过一道评审，评审的出边唯一（无打回）。"""
    from langgraph.checkpoint.memory import InMemorySaver

    from starforge.orchestration.multiagent import build_multiagent

    g = await build_multiagent(checkpointer=InMemorySaver())
    edges = [(e.source, e.target) for e in g.get_graph().edges]
    # 评审只出建议、不打回 —— 重跑会让研究员重新联网，且被否决那轮的正文已经流出去了
    assert [t for s, t in edges if s == "reviewer"] == ["memory_postprocess"]
    assert {t for s, t in edges if s == "memory_postprocess"} == {"profile_updater"}
    # 评审标准按路由分流：observe/data/chat 不过评审，直接沉淀
    from starforge.orchestration.multiagent import AgentState, route_after_compose
    for route in ("observe", "data", "chat"):
        s = AgentState(request="x", next=route)
        assert route_after_compose(s) == "memory_postprocess", f"{route} 不该接评审"
    for route in ("research", "teach", "person"):
        s = AgentState(request="x", next=route)
        assert route_after_compose(s) == "reviewer", f"{route} 应接评审"
    # 拒绝不沉淀记忆
    assert route_after_compose(AgentState(request="x", next="refuse")) == "__end__"
    # 记忆高置信命中 → 跳过评审（评审要求真实依据，而记忆版报告本就不该联网取证）
    assert route_after_compose(AgentState(request="x", next="research",
                                          memory_high=True)) == "memory_postprocess"


def test_teach_and_person_go_through_reviewer():
    """科普与名人传记必须经评审——用真实编译图的边断言，不做字符串匹配。"""
    asyncio.run(_assert_edges())


async def _assert_team_edges():
    """团队子图接线断言：总指挥在里面交接，主图只剩 team → compose 两个节点。

    这套接线错了不会在离线单测里露头（单测直接调节点函数），只会在真跑一轮时表现为
    总指挥压根派不出去（用户拿到一个空 answer）。
    """
    from langgraph.checkpoint.memory import InMemorySaver

    from starforge.orchestration.multiagent import _TEAM_WORKERS, build_multiagent

    g = await build_multiagent(checkpointer=InMemorySaver())
    nodes = set(g.get_graph().nodes)
    # 五个专家 + 闲聊 + 守门员都只在团队子图里，**不再是主图节点**
    for name in _TEAM_WORKERS:
        assert name not in nodes, f"{name} 不该再是主图节点"
    assert {"team", "compose", "reviewer", "memory_postprocess",
            "profile_updater", "summarize",
            "begin_turn"} <= nodes, sorted(nodes)
    edges = [(e.source, e.target) for e in g.get_graph().edges]
    # 主链路：整句安全门 → team → 组装 → 决定过不过评审。
    # 安全门必须在 team **之前**：整句判定要绕开拆解（见 safety_gate_node 的说明）。
    # 记忆加载没有独立节点 —— 它在 safety_gate 节点内与判定并行（gather），
    # 图上只见 summarize → safety_gate（见 safety_gate_node 的 docstring）。
    assert ("summarize", "safety_gate") in edges
    assert {t for s, t in edges if s == "safety_gate"} == {"refuse", "team"}
    assert ("refuse", "__end__") in edges, "拒绝必须直接结束，不沉淀记忆"
    assert ("team", "compose") in edges
    assert {t for s, t in edges if s == "compose"} == {"__end__", "reviewer", "memory_postprocess"}


def test_team_subgraph_is_wired_and_experts_are_workers():
    """总指挥是团队里的一员，专家在它下面以 worker 形式存在，主图不认识它们。"""
    asyncio.run(_assert_team_edges())


def test_compose_path_map_covers_every_route_it_can_return():
    """条件边的 path_map 必须**列全**路由函数的每一种返回值。

    漏一个不是"走默认分支"（LangGraph 没有默认分支），而是**构图时就 KeyError**：
    `memory_postprocess` 曾漏过一次，症状是记忆高置信命中的请求直接崩在图构造上 ——
    而单测只直接调路由函数，看不见这张表。这里把路由函数的真实返回值喂回图里对照。
    """
    from langgraph.checkpoint.memory import InMemorySaver

    from starforge.orchestration.multiagent import (
        AgentState, build_multiagent, route_after_compose,
    )

    g = asyncio.run(build_multiagent(checkpointer=InMemorySaver()))
    # 条件边的分支名在 `target` 上（`data` 对条件边是 None）
    mapped = {e.target for e in g.get_graph().edges if e.source == "compose"}
    # 把 route_after_compose 在**每一种输入**下的返回值都算出来，逐个要求它在表里
    for route in ("research", "teach", "person", "observe", "data", "chat", "refuse"):
        for mem in (False, True):
            got = route_after_compose(AgentState(request="x", next=route, memory_high=mem))
            assert got in mapped, f"route_after_compose({route}, memory_high={mem}) = {got!r} 不在 path_map {mapped} 里"


def test_review_criteria_by_route():
    """评审标准须按路由区分：研究报告看来源，科普看通俗，人物看史实。"""
    from starforge.orchestration.multiagent import _REVIEW_CRITERIA

    assert set(_REVIEW_CRITERIA) == {"research", "teach", "person"}
    assert "来源" in _REVIEW_CRITERIA["research"]
    assert "通俗" in _REVIEW_CRITERIA["teach"]
    assert "史实" in _REVIEW_CRITERIA["person"]


def test_ask_endpoint_appends_review_only_when_failed(monkeypatch):
    """/api/ask（非流式端点）也必须只在未通过时附评语。直接调真实端点函数；漏传
    review_pass 时默认 False，会让「通过」那轮的评语也被拼上 —— 流式端点对，这里错。
    """
    from starforge.routers import ask as ask_mod
    from starforge.schemas.ask import AskRequest

    review = {}

    class _FakeGraph:
        async def ainvoke(self, state, config=None):
            return {"next": "research", "answer": "正文", "memory_hits": 0, **review}

    async def _get():
        return _FakeGraph()

    monkeypatch.setattr(ask_mod, "_get_multiagent", _get)
    call = lambda: asyncio.run(  # noqa: E731
        ask_mod.ask(AskRequest(request="q", thread_id="t"))
    )

    review.update(review_pass=False, review_comment="建议补充来源")
    failed = call()
    assert "评审建议" in failed.answer and "建议补充来源" in failed.answer

    review.update(review_pass=True, review_comment="内容充分，来源可靠")
    ok = call()
    assert ok.answer == "正文", f"通过却附加了评语: {ok.answer}"
