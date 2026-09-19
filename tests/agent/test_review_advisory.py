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


def test_reviewer_outputs_pass_only():
    """reviewer_node 不得再返回 retry_count（字段已从 AgentState 移除）。"""
    state = AgentState(answer="木星大红斑是一次持续数百年的巨型反气旋风暴，"
                              "由哈勃与朱诺号观测证实，详见 NASA 与 ESA 公报。")
    out = reviewer_node(state)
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
        return (await run_case(cp, False, "t-fail"),
                await run_case(cp, True, "t-pass"))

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


def test_teach_and_person_go_through_reviewer():
    """科普与名人传记必须经评审——用真实编译图的边断言，不做字符串匹配。"""
    asyncio.run(_assert_edges())


def test_compound_request_loop_edges():
    """复合请求的循环接线：调度扇出、游标推进、合成收口。"""
    asyncio.run(_assert_loop_edges())


async def _assert_edges():
    """专家经条件边 `route_after_expert` 到 reviewer 或 memory_postprocess 的路径断言：
    teach/person 过评审，observe/data/chat 不过；复合请求（多子任务）一律先去 collect。"""
    from langgraph.checkpoint.memory import InMemorySaver

    from starforge.orchestration.multiagent import build_multiagent

    g = await build_multiagent(checkpointer=InMemorySaver())
    edges = [(e.source, e.target) for e in g.get_graph().edges]
    # 六个专家都直连条件边：单意图去 reviewer/memory_postprocess，复合请求去 collect
    for node in ("researcher", "science_teacher", "celebrity",
                 "observer", "data_researcher", "chatbot"):
        targets = {t for s, t in edges if s == node}
        assert targets == {"reviewer", "memory_postprocess", "collect"}, f"{node} 的出边不对: {targets}"
    # 路由行为：需要评审的三条走 reviewer，其余直接沉淀
    from starforge.orchestration.multiagent import AgentState, route_after_expert
    for route in ("observe", "data", "chat"):
        s = AgentState(request="x", next=route)
        assert route_after_expert(s) == "memory_postprocess", f"{route} 不该接评审"
    for route in ("research", "teach", "person"):
        s = AgentState(request="x", next=route)
        assert route_after_expert(s) == "reviewer", f"{route} 应接评审"
    # 多子任务（复合请求）不分路由，一律先攒着，末尾由 synthesize 合成一份
    subs = [{"route": "research", "request": "a", "label": "A"},
            {"route": "observe", "request": "b", "label": "B"}]
    assert route_after_expert(AgentState(request="x", next="research",
                                         subtasks=subs)) == "collect"
    # reviewer 的出边唯一，且无回边（无打回）
    assert [t for s, t in edges if s == "reviewer"] == ["memory_postprocess"]


async def _assert_loop_edges():
    """循环体接线断言：dispatcher 扇出到六个专家，collect 按游标决定回调度还是去合成。

    这套接线错了不会在单意图测试里露头（那条边根本不经过），只会在复合请求上表现为
    子任务少跑一个、或合成节点永不被调度（用户拿到空白回答）。
    """
    from langgraph.checkpoint.memory import InMemorySaver

    from starforge.orchestration.multiagent import (
        AgentState, build_multiagent, route_after_collect, route_after_supervisor,
        route_from_dispatcher,
    )

    g = await build_multiagent(checkpointer=InMemorySaver())
    edges = [(e.source, e.target) for e in g.get_graph().edges]
    assert {t for s, t in edges if s == "dispatcher"} == {
        "researcher", "science_teacher", "celebrity",
        "observer", "data_researcher", "chatbot"}
    assert {t for s, t in edges if s == "collect"} == {"dispatcher", "synthesize"}
    assert [t for s, t in edges if s == "synthesize"] == ["reviewer"]

    subs = [{"route": "research", "request": "a", "label": "A"},
            {"route": "observe", "request": "b", "label": "B"}]
    # 第二个子任务：cursor=1 < len=2 → 回调度器；此时读的是 **第二个**子任务的路由，
    # 不是被钉成 subtasks[0] 的 state.next（那是让第二个子任务跑错专家的那个 bug）
    s = AgentState(request="x", next="research", subtasks=subs, cursor=1)
    assert route_after_collect(s) == "dispatcher"
    assert route_from_dispatcher(s) == "observer"
    # 全部跑完 → 合成
    assert route_after_collect(AgentState(request="x", subtasks=subs, cursor=2)) == "synthesize"
    # 单意图不进循环
    assert route_after_supervisor(AgentState(request="x", next="research")) == "researcher"
    assert route_after_supervisor(AgentState(request="x", next="x",
                                            subtasks=subs)) == "dispatcher"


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
