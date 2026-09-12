"""SSE 流式的过滤规则（全部离线，用假图喂事件，不调 LLM）。

`stream_mode="messages"` 流的是 **token 级增量**（实测 1881 个块、平均 1.7 字/块）。
所以任何"按块"做的过滤都作用在词一级上——这正是出问题的地方：
原先 `_is_process_text` 逐块套用，会把正文中间的常用词当成过程文字删掉，
**而且没有任何提示**（"大红斑正在缩小" → "大红斑缩小"）。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.multiagent import stream_answer  # noqa: E402


class _Msg:
    def __init__(self, content="", type="AIMessageChunk", tool_call_chunks=None,
                 usage_metadata=None):
        self.content = content
        self.type = type
        self.tool_call_chunks = tool_call_chunks or []
        self.tool_calls = []
        self.usage_metadata = usage_metadata


class _FakeGraph:
    """只实现 stream_answer 用到的两个方法。"""

    def __init__(self, events, final=None):
        self._events = events
        self._final = final or {}

    async def astream(self, *a, **kw):
        for e in self._events:
            yield e

    async def aget_state(self, config):
        return type("S", (), {"values": self._final})()


def _sub(content, node="researcher"):
    """一条子图消息事件。"""
    return ((f"{node}:run-1",), (_Msg(content=content), {"langgraph_node": node}))


def _main(content, node):
    """一条主图消息事件（path 为空）。"""
    return ((), (_Msg(content=content), {"langgraph_node": node}))


async def _collect(events, final=None):
    out = []
    async for ev in stream_answer("问题", thread_id="t", graph=_FakeGraph(events, final)):
        out.append(ev)
    return out


def _text(events):
    return "".join(ev["delta"] for ev in events if ev.get("delta"))


def test_midanswer_common_words_are_not_dropped():
    """正文中间的 "正在"/"现在" 这类词不能被删。

    这是 token 级过滤最危险的失败模式：删掉的是词，用户看到的是残缺句子，
    却没有任何错误提示 —— 比报错难发现得多。
    """
    events = asyncio.run(_collect([
        _sub("木星"), _sub("大红斑"), _sub("正在"), _sub("缩小"), _sub("。"),
    ]))
    assert _text(events) == "木星大红斑正在缩小。", f"正文被删字: {_text(events)!r}"


def test_midanswer_现在_也不被误删():
    events = asyncio.run(_collect([_sub("目前"), _sub("现在"), _sub("观测到")]))
    assert _text(events) == "目前现在观测到"


def test_leading_process_text_is_dropped():
    """开头的"我来搜索…"仍要挡掉 —— 那是节点启动时的过程话，不是报告内容。"""
    events = asyncio.run(_collect([
        _sub("我来搜索一下"), _sub("木星大红斑的成因"),
    ]))
    assert "我来搜索" not in _text(events), f"过程话没被挡掉: {_text(events)!r}"


def test_only_first_chunk_is_filtered():
    """过滤只作用于每条路径的第一个块。

    放宽的代价：跨多个块的过程话可能漏出去（比如 "我来" + "搜索"）。
    这是**有意选择**——漏一句过程话比删掉正文里的词轻得多。
    """
    events = asyncio.run(_collect([
        _sub("木星"),   # 第一块不是过程话 → 之后一律放行
        _sub("正在"),
        _sub("现在"),
    ]))
    assert _text(events) == "木星正在现在"


def test_tool_result_messages_are_skipped():
    """工具返回（type="tool"）不能混进正文。"""
    events = asyncio.run(_collect([
        (("researcher:run-1",), (_Msg(content="搜索结果一大段", type="tool"), {})),
        _sub("正文"),
    ]))
    assert _text(events) == "正文"


def test_memory_subagent_is_always_excluded():
    """记忆子 agent 的输出永远不进正文。"""
    events = asyncio.run(_collect([
        (("memory_creator:run-1",), (_Msg(content="已存入记忆"), {})),
        _sub("正文"),
    ]))
    assert _text(events) == "正文"


def test_main_graph_process_nodes_are_excluded():
    """supervisor / reviewer / memory_postprocess 等主图节点的输出不进正文。"""
    events = asyncio.run(_collect([
        _main('{"next":"research"}', "supervisor"),
        _main('{"pass":true}', "reviewer"),
        _main("真正要展示的闲聊回答", "chatbot"),
    ]))
    assert _text(events) == "真正要展示的闲聊回答"


def test_initial_status_is_always_emitted():
    """先推一个初态，覆盖"检索/路由期间无输出"的空白期，前端才不会以为卡住。"""
    events = asyncio.run(_collect([]))
    assert events and events[0].get("status"), f"没有初态事件: {events}"


def test_tool_call_emits_status_not_content():
    """工具调用只推进度提示，不把参数/结果混进正文。"""
    chunk = {"name": "search_web", "id": "call-1", "args": "", "index": 0}
    events = asyncio.run(_collect([
        (("researcher:run-1",), (_Msg(content="", tool_call_chunks=[chunk]), {})),
        _sub("正文"),
    ]))
    assert any("搜索" in (ev.get("status") or "") for ev in events), f"没有搜索进度提示: {events}"
    assert _text(events) == "正文"


def test_same_tool_call_status_only_once():
    """同一次工具调用分多个 chunk 到达，进度提示只推一次。"""
    chunks = [
        {"name": "search_web", "id": "c1", "args": "", "index": 0},
        {"name": None, "id": "c1", "args": '{"query"', "index": 0},
        {"name": None, "id": "c1", "args": ': "木星"}', "index": 0},
    ]
    events = asyncio.run(_collect([
        (("researcher:run-1",), (_Msg(content="", tool_call_chunks=[c]), {})) for c in chunks
    ]))
    assert sum(1 for ev in events if "搜索" in (ev.get("status") or "")) == 1, f"{events}"


# ── 末尾说明：必须是 notice，不能是 status ─────────────────────────────────

def test_evidence_caveat_is_a_notice_not_a_status():
    """证据不足的说明必须用 notice 帧 —— 用 status 会被前端静默丢掉。

    前端的 status 只在"尚无正文"时展示（见 web/src/store.ts），因为 status 说的是
    "还在等什么"，正文一出现它就没意义了。而这条警告**总是发生在正文之后**
    （要等图跑完才知道 evidence_ok），所以用 status 等于用户永远看不到。
    """
    events = asyncio.run(_collect([_sub("正文")], final={"evidence_ok": False}))
    notices = [ev["notice"] for ev in events if ev.get("notice")]
    assert notices, f"没有 notice 帧: {events}"
    assert "来源" in notices[0]
    assert not any("来源" in (ev.get("status") or "") for ev in events), \
        "混进了 status 帧（前端会丢弃）"


def test_no_caveat_when_evidence_ok():
    """证据充分时不该多一句话 —— 常态路径上不能平白多出警告。"""
    events = asyncio.run(_collect([_sub("正文")], final={"evidence_ok": True}))
    assert not [ev for ev in events if ev.get("notice")]


def test_caveat_comes_after_all_deltas():
    """说明必须排在正文之后，否则会被后续 delta 挤到中间。"""
    events = asyncio.run(_collect([_sub("正"), _sub("文")], final={"evidence_ok": False}))
    kinds = ["delta" if ev.get("delta") else "notice" for ev in events
             if ev.get("delta") or ev.get("notice")]
    assert kinds == ["delta", "delta", "notice"], f"帧顺序不对: {kinds}"


def test_caveat_does_not_break_missing_state():
    """读不到图状态（异常）时不该冒出警告 —— 宁可不提示，不能误报。"""
    events = asyncio.run(_collect([_sub("正文")], final={}))
    assert not [ev for ev in events if ev.get("notice")]


# ── 工具结果帧 ─────────────────────────────────────────────────────────────

def _tool_event(name, content, node="researcher"):
    m = _Msg(content=content, type="tool")
    m.name = name
    return ((f"{node}:run-1",), (m, {}))


def test_tool_result_frame_reports_success():
    """工具跑完要报结果 —— 原先只报"正在搜"，结果被整条丢弃，
    于是搜索失败在界面上完全不可见。"""
    events = asyncio.run(_collect([
        _tool_event("search_web", "- 标题一: https://a\n摘要\n- 标题二: https://b\n摘要"),
    ]))
    results = [ev["tool_result"] for ev in events if ev.get("tool_result")]
    assert results, f"没有 tool_result 帧: {events}"
    r = results[0]
    assert r["ok"] is True and r["label"] == "联网搜索"
    assert r["summary"] == "找到 2 条资料", r["summary"]


def test_tool_result_frame_reports_failure():
    """失败的搜索必须报出来（且用 ok=False 让前端能区别着色）。"""
    from starforge.tools.contract import tool_failure

    events = asyncio.run(_collect([
        _tool_event("search_web", tool_failure("搜索", "所有 provider 均失败")),
    ]))
    r = next(ev["tool_result"] for ev in events if ev.get("tool_result"))
    assert r["ok"] is False, "失败的工具被报成了成功"
    assert r["summary"] == "失败"


def test_tool_result_failure_does_not_leak_exception_text():
    """失败摘要不能把异常原文塞进去 —— 可能有几百字（堆栈/URL），
    用户只需要知道"这次没取到"。"""
    from starforge.tools.contract import tool_failure

    long_exc = "Error: " + "很长的堆栈" * 40
    events = asyncio.run(_collect([_tool_event("search_web", tool_failure("搜索", long_exc))]))
    r = next(ev["tool_result"] for ev in events if ev.get("tool_result"))
    assert len(r["summary"]) <= 40, f"摘要过长: {r['summary']}"


def test_unknown_tool_still_reports_and_uses_raw_name():
    """不在标签表里的工具也要报（回退用原工具名），不能静默丢弃。"""
    events = asyncio.run(_collect([_tool_event("some_new_tool", "结果正文")]))
    r = next(ev["tool_result"] for ev in events if ev.get("tool_result"))
    assert r["label"] == "some_new_tool" and r["ok"] is True


def test_tool_result_content_never_enters_the_answer():
    """工具结果只进 tool_result 帧，绝不混进正文。"""
    events = asyncio.run(_collect([
        _tool_event("search_web", "- 标题: https://a\n搜索摘要正文"),
        _sub("真正的回答"),
    ]))
    assert _text(events) == "真正的回答"


# ── 用量帧（底部状态条的数据来源）──────────────────────────────────────────

def _usage_event(node="researcher", content="", **um):
    """带用量的那一块。**内容为空**是它的常态 —— 这正是它容易被静默丢掉的原因。"""
    m = _Msg(content=content, usage_metadata=um)
    return ((f"{node}:run-1",), (m, {"langgraph_node": node}))


_USAGE = dict(input_tokens=1000, output_tokens=120,
              input_token_details={"cache_read": 710})


def test_usage_frame_is_emitted_from_an_empty_chunk():
    """用量挂在**内容为空**的块上，必须先于"内容为空就跳过"处理。

    这是 `usage_log` 中间件踩过的同一个坑的另一面：那里的症状是日志永远是空的，
    这里的症状会变成底部状态条永远显示 0 —— 数据其实一直流过来了。
    """
    events = asyncio.run(_collect([_sub("正"), _usage_event(**_USAGE), _sub("文")]))
    usages = [ev["usage"] for ev in events if ev.get("usage")]
    assert usages, f"用量帧没发出: {events}"
    assert usages[0]["input"] == 1000 and usages[0]["output"] == 120
    assert usages[0]["cache_read"] == 710


def test_usage_chunk_with_content_does_not_swallow_text():
    """个别 provider 会把用量挂在**有正文**的那一块上 —— 不能提前 continue 吞掉正文。"""
    events = asyncio.run(_collect([
        _usage_event(content="这句话必须留住", **_USAGE),
    ]))
    assert "这句话必须留住" in _text(events), f"正文被吞: {_text(events)!r}"


class _SlowGraph:
    """首块 token 与用量块之间隔 60ms，用来验证耗时确实被量到（而不是恒为 0）。"""

    async def astream(self, *a, **kw):
        yield _sub("第一块")
        await asyncio.sleep(0.06)
        yield _usage_event(**_USAGE)

    async def aget_state(self, config):
        return type("S", (), {"values": {}})()


def test_usage_measures_generation_time():
    """耗时从该次执行的**首块 token**算起 —— 不是从提问题算起（那样会把检索/路由算进去）。"""
    out = []
    async def go():
        async for ev in stream_answer("问题", thread_id="t", graph=_SlowGraph()):
            out.append(ev)
    asyncio.run(go())
    u = next(ev["usage"] for ev in out if ev.get("usage"))
    assert u["gen_ms"] >= 50, f"生成耗时没量到: {u}"
    assert u["gen_ms"] < 3000, f"量到的不像是生成耗时: {u}"


def test_memory_subagent_usage_is_not_billed_to_the_answer():
    """记忆子 Agent 的用量是后台沉淀的开销，不该算进这次回答。"""
    m = _Msg(usage_metadata=_USAGE)
    events = asyncio.run(_collect([
        (("memory_creator:run-1",), (m, {})),
        _usage_event(**_USAGE),
    ]))
    assert len([ev for ev in events if ev.get("usage")]) == 1, "记忆子 Agent 的用量被算进来了"


def test_usage_absent_is_silent():
    """没有用量信息时不发帧 —— 换 provider / 换模型不该让状态条冒出 0 的假数据。"""
    events = asyncio.run(_collect([_sub("正文")]))
    assert not [ev for ev in events if ev.get("usage")]


def test_tool_time_is_not_counted_as_model_time():
    """agent 里是"模型→工具→模型"，第二轮模型耗时不能把中间的**工具耗时**算进去。

    不重置计时起点的话，一次 30 秒的联网会被记成模型的生成耗时，
    状态条上就会显示一个不可能的高 tok/s（或者反过来，一个低得离谱的）。
    """
    class _GraphWithSlowTool:
        async def astream(self, *a, **kw):
            yield _sub("第一轮模型输出")
            yield _usage_event(**_USAGE)
            yield _tool_event("search_web", "- 标题: https://a\n摘要")
            await asyncio.sleep(0.15)          # 假装工具跑了 150ms
            yield _sub("第二轮模型输出")
            yield _usage_event(**_USAGE)

        async def aget_state(self, config):
            return type("S", (), {"values": {}})()

    out = []
    async def go():
        async for ev in stream_answer("问题", thread_id="t", graph=_GraphWithSlowTool()):
            out.append(ev)
    asyncio.run(go())
    gens = [ev["usage"]["gen_ms"] for ev in out if ev.get("usage")]
    assert len(gens) == 2, gens
    assert gens[1] < 120, f"第二轮模型耗时把工具耗时算进去了: {gens}"


# ── 工具耗时：一批并行工具只该算一次 ──────────────────────────────────────

class _GraphWithParallelTools:
    """一次模型调用**同时**派发三个工具，各自在不同时刻返回。"""

    async def astream(self, *a, **kw):
        yield _sub("我先搜三个方向")
        yield _usage_event(**_USAGE)          # 模型出完 → 三个工具同时被派发
        await asyncio.sleep(0.10)
        yield _tool_event("search_web", "- 标题: https://a\n摘要")
        await asyncio.sleep(0.10)
        yield _tool_event("fetch_web_page", "正文")
        await asyncio.sleep(0.05)
        yield _tool_event("get_asteroid_data", "数据")
        yield _sub("搜完了，我来汇总")
        yield _usage_event(**_USAGE)          # 又轮到模型 → 这一批到此结束

    async def aget_state(self, config):
        return type("S", (), {"values": {}})()


def _run(graph):
    out = []
    async def go():
        async for ev in stream_answer("问题", thread_id="t", graph=graph):
            out.append(ev)
    asyncio.run(go())
    return out


def test_parallel_tools_report_one_span_not_a_sum():
    """并行的一批工具只报**一段**墙钟时间。

    这是实测踩出来的：一次研究里 10 次工具调用只对应 7 次模型调用 ——
    一次模型响应会同时派发好几个搜索。第一版给每个工具单独计时并让前端相加，
    于是三个并行 250ms 的搜索结果被记成 750ms；只记第一个又让其余全是 0
    （实测 10 次里 7 次是 0）。取"这一批从派发到最后一个返回"才对：
    并行自然只算一次，而且那正是用户实际等的那段。
    """
    events = _run(_GraphWithParallelTools())
    spans = [ev["tool_time"] for ev in events if "tool_time" in ev]
    assert len(spans) == 1, f"一批工具报了 {len(spans)} 段时间，应当只有一段: {spans}"
    assert 200 <= spans[0] < 600, f"这一批实际约 250ms，报成了 {spans[0]}ms"


def test_last_batch_is_still_reported_when_no_model_call_follows():
    """工具跑完这轮就结束时，这段耗时不能丢（正常路径由下一次模型调用结账）。"""

    class _GraphEndingOnTools:
        async def astream(self, *a, **kw):
            yield _sub("先出模型")
            yield _usage_event(**_USAGE)
            await asyncio.sleep(0.08)
            yield _tool_event("search_web", "- 标题: https://a\n摘要")

        async def aget_state(self, config):
            return type("S", (), {"values": {}})()

    events = _run(_GraphEndingOnTools())
    spans = [ev["tool_time"] for ev in events if "tool_time" in ev]
    assert spans and spans[0] >= 60, f"最后一批工具的耗时丢了: {spans}"


def test_no_tool_time_when_no_tool_ran():
    """没跑工具就不该有这段 —— 状态条上冒出一个 0 会让人以为工具是瞬间跑完的。"""
    events = _run(_SlowGraph())
    assert not [ev for ev in events if "tool_time" in ev]
