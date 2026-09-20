"""SSE 流式的过滤规则（全部离线，用假图喂事件，不调 LLM）。

`stream_mode="messages"` 流的是 **token 级增量**（平均 1.7 字/块），所以"按块"的过滤作用
在词一级上：逐块套 `_is_process_text` 会删掉正文中间的常用词，**且没有任何提示**
（"大红斑正在缩小" → "大红斑缩小"）。
"""
import asyncio

from starforge.orchestration.multiagent import _is_parallel_branch, _owner_of, stream_answer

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
        # 真图现在用 stream_mode=["messages","custom"]，产出 (path, mode, payload)
        # 三元组。假图照同样形状喂，否则测的就不是真代码走的那条路。
        for e in self._events:
            yield e

    async def aget_state(self, config):
        return type("S", (), {"values": self._final})()

def _sub(content, node="researcher"):
    """一条子图消息事件。"""
    return ((f"{node}:run-1",), "messages", (_Msg(content=content), {"langgraph_node": node}))

def _main(content, node):
    """一条主图消息事件（path 为空）。"""
    return ((), "messages", (_Msg(content=content), {"langgraph_node": node}))

def _progress(name, path=("researcher:run-1",), content=None):
    """一条**进度自定义事件** —— 由中间件 `emit_progress` 发出，与路径形状无关。

    `content=None` 表示"工具开始"（tool_start），给了内容表示"工具结束"（tool_result）。
    """
    if content is None:
        return (path, "custom", {"progress": "tool_start", "name": name})
    return (path, "custom", {"progress": "tool_result", "name": name, "content": content})

async def _collect(events, final=None):
    out = []
    async for ev in stream_answer("问题", thread_id="t", graph=_FakeGraph(events, final)):
        out.append(ev)
    return out

def _text(events):
    return "".join(ev["delta"] for ev in events if ev.get("delta"))

def test_midanswer_common_words_are_not_dropped():
    """正文中间的 "正在"/"现在" 这类词不能被删 —— token 级过滤删掉的是词，
    用户看到的是残缺句子却没有任何错误提示，比报错难发现得多。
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
    """过滤只作用于每条路径的第一个块 —— 代价是跨多个块的过程话（"我来" + "搜索"）
    可能漏出去，这是**有意选择**：漏一句过程话比删掉正文里的词轻得多。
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
        (("researcher:run-1",), "messages", (_Msg(content="搜索结果一大段", type="tool"), {})),
        _sub("正文"),
    ]))
    assert _text(events) == "正文"

def test_memory_subagent_is_always_excluded():
    """记忆子 agent 的输出永远不进正文。"""
    events = asyncio.run(_collect([
        (("memory_creator:run-1",), "messages", (_Msg(content="已存入记忆"), {})),
        _sub("正文"),
    ]))
    assert _text(events) == "正文"

def test_main_graph_process_nodes_are_excluded():
    """主图上除 compose 外的节点输出都不进正文。

    summarize / reviewer / memory_postprocess / profile_updater 都是过程节点：
    它们的话（对话摘要、评审 JSON、记忆决策）混进正文会让用户看到一份夹着内部
    判断的答案。**闲聊不再是主图节点** —— 它现在是团队里的一个 worker。
    """
    events = asyncio.run(_collect([
        _main("这是压缩后的对话摘要", "summarize"),
        _main('{"pass":true,"comment":""}', "reviewer"),
        _main('{"save_type":"new"}', "memory_postprocess"),
        _main("合成后要展示的答案", "compose"),
    ]))
    assert _text(events) == "合成后要展示的答案", f"过程节点漏进正文: {_text(events)!r}"

def test_initial_status_is_always_emitted():
    """先推一个初态，覆盖"检索/路由期间无输出"的空白期，前端才不会以为卡住。"""
    events = asyncio.run(_collect([]))
    assert events and events[0].get("status"), f"没有初态事件: {events}"

def test_tool_start_emits_status_not_content():
    """工具**开始**推一条进度提示，正文不受影响。

    进度现在是中间件显式发的自定义事件，**不再从 `tool_call_chunks` 反推** ——
    反推那套要按命名空间判归属，而并行分支的命名空间里没有专家名（`('team','1')`），
    整条会被丢掉（实测用户对着 98.5 秒空白）。显式事件与路径形状无关。
    """
    events = asyncio.run(_collect([_progress("search_web"), _sub("正文")]))
    assert any("搜索" in (ev.get("status") or "") for ev in events), f"没有搜索进度提示: {events}"
    assert _text(events) == "正文"


def test_one_tool_call_yields_exactly_one_status():
    """一次工具调用只推一条进度 —— 去重现在是**中间件的天然属性**（每次调用发一次），
    不再需要流式层自己拿 `工具名:id` 去记集合。"""
    events = asyncio.run(_collect([_progress("search_web")]))
    assert sum(1 for ev in events if "搜索" in (ev.get("status") or "")) == 1, f"{events}"

# ── 多部分请求：中间专家正文压制，只流合成答案 ──────────────────────────
#
# 真实结构：团队是主图里的一个节点，专家又是团队下面的一个节点，所以路径是
# `('team:x', 'researcher:y')` 两层。归类取**团队之后那一段**（`_owner_of`）。

def _declared(n=2):
    """总指挥调 declare_parts 的工具回执（走总指挥子图）。"""
    m = _Msg(content=f"已声明共 {n} 个部分：研究、观测", type="tool")
    m.name = "declare_parts"
    return (("team:run-1", "supervisor:run-2"), "messages",
            (m, {"langgraph_node": "tools"}))

def _sup_node(content, node="agent"):
    """总指挥（库的 react agent，内部节点名是 agent）的一条消息。"""
    return (("team:run-1", "supervisor:run-2"), "messages", (_Msg(content=content), {"langgraph_node": node}))

def _expert(content, node="researcher"):
    return (("team:run-1", f"{node}:run-3"), "messages", (_Msg(content=content), {"langgraph_node": node}))

def _compose(content):
    return _main(content, "compose")


def test_multi_part_hides_expert_bodies():
    """多部分请求：各专家的半成品正文一律不流，用户只看到末尾合成的**一份**答案。

    判据是总指挥自己调的 `declare_parts`，不是数专家个数 —— 中间正文必须在流出去
    **之前**就决定压不压，等末尾统计已经收不回了。
    """
    events = asyncio.run(_collect([
        _declared(2),
        _expert("这是研究员的半成品正文"),
        _expert("这是观星专家的半成品正文", node="observer"),
        _compose("合成后的最终答案"),
    ]))
    assert _text(events) == "合成后的最终答案", f"中间正文漏出去了: {_text(events)!r}"


def test_multi_part_announces_part_count():
    """声明部分数时推一条汇总进度 —— 中间正文被压，这条是唯一能让用户知道
    "这次要跑几个部分"的信号。"""
    events = asyncio.run(_collect([_declared(2), _expert("半成品"), _compose("合成")]))
    assert any("2 个部分" in (ev.get("status") or "") for ev in events), f"{events}"


def test_multi_part_keeps_tool_progress_during_the_run():
    """压制只针对正文：工具进度与结果帧照常放行 —— 依次处理期间用户全靠它们知道还在干活。"""
    events = asyncio.run(_collect([
        _declared(2),
        _tool_event("search_web", "- 标题: https://a\n摘要"),
        _expert("半成品正文"),
    ]))
    assert any(ev.get("tool_result") for ev in events), f"工具结果帧被压掉了: {events}"
    assert _text(events) == "", f"半成品正文漏了: {_text(events)!r}"


def test_supervisor_own_messages_never_reach_the_user():
    """总指挥的话一律不放行 —— 最终答案由 compose 组装，它写的那份是要丢掉的那份。

    放行的后果是**两份答案**：先是总指挥自己写的一版，再是 compose 合成的另一版，
    用户看到同一件事被说了两遍。
    """
    events = asyncio.run(_collect([
        _sup_node("研究木星大红斑的进展。"),          # 交接前的任务说明
        _expert("研究员报告正文"),
        _sup_node("以上就是全部内容。"),              # 它自己的收尾
        _compose("最终答案"),
    ]))
    text = _text(events)
    # 单部分路径下专家正文本来就该流（见下一条测试），这里只锁总指挥自己那两句
    assert "研究木星大红斑的进展" not in text, f"交接前的任务说明漏进正文了: {text!r}"
    assert "以上就是全部内容" not in text, f"总指挥的收尾漏进正文了: {text!r}"
    assert text == "研究员报告正文最终答案", f"{text!r}"


def test_single_part_still_streams_expert_body():
    """单部分（总指挥没声明多部分）走今天那条路：专家正文照常逐字流出。"""
    events = asyncio.run(_collect([
        _sup_node("研究木星大红斑。"),
        _expert("研究员的正常报告正文"),
    ]))
    assert _text(events) == "研究员的正常报告正文", f"单部分被误压制: {_text(events)!r}"


def test_declared_one_part_still_streams_expert_body():
    """模型明确声明"1 个部分"时同样不压制 —— 判据是 >1，不是"调过 declare_parts"。"""
    events = asyncio.run(_collect([
        _declared(1),
        _expert("研究员的正常报告正文"),
    ]))
    assert _text(events) == "研究员的正常报告正文", f"单部分被误压制: {_text(events)!r}"


def test_summarize_before_declare_does_not_lock_in_single_part():
    """supervisor 之前还有出 LLM 的主图节点（summarize 轮满 10 才跑）。

    若在声明到达前就把"1 个"钉死并缓存，后面真来的多部分请求就不再压制 ——
    症状只是"中间正文多流了一段"，极难联想到是这里。
    """
    events = asyncio.run(_collect([
        _main("这是压缩后的对话摘要", "summarize"),
        _declared(2),
        _expert("这是研究员的半成品正文"),
        _compose("合成后的最终答案"),
    ]))
    assert _text(events) == "合成后的最终答案", f"前置节点把判定钉死了: {_text(events)!r}"


# ── 工具结果帧 ─────────────────────────────────────────────────────────────

def _tool_event(name, content, node="researcher"):
    """工具**结束**的进度事件（与真图同形状：走 custom 模式）。"""
    return _progress(name, path=(f"{node}:run-1",), content=content)

def test_tool_result_frame_reports_success():
    """工具跑完要报结果 —— 只报"正在搜"、把结果整条丢弃的话，
    搜索失败在界面上完全不可见。"""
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
    """失败摘要不能把异常原文塞进去 —— 可能有几百字，用户只需要知道"这次没取到"。"""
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
    return ((f"{node}:run-1",), "messages", (m, {"langgraph_node": node}))

_USAGE = dict(input_tokens=1000, output_tokens=120,
              input_token_details={"cache_read": 710})

def test_usage_frame_is_emitted_from_an_empty_chunk():
    """用量挂在**内容为空**的块上，必须先于"内容为空就跳过"处理，否则底部状态条
    永远是 0 —— 数据其实一直流过来了。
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
    """第二轮模型耗时不能把中间的**工具耗时**算进去 —— 不重置计时起点的话，一次 30 秒的
    联网会被记成模型的生成耗时，状态条上显示一个不可能的高 tok/s。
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

    每个工具单独计时再让前端相加，三个并行 250ms 的搜索会被记成 750ms；只记第一个又让
    其余全是 0。取"这一批从派发到最后一个返回"，并行自然只算一次 —— 也正是用户等的那段。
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

# ── 消息归属：取"团队之后那一段"，不是最后一段 ────────────────────────────
#
# worker 内部是单节点图还是完整 agent 图（里面还有 model / tools）会随实现方式变，
# 命名空间的链长跟着变。归类只看"团队里的哪个节点"，换实现方式时才知道该不该动这里。

def test_owner_is_the_team_level_segment():
    """当前形状：worker 是单节点图，链长 2。"""
    assert _owner_of(("team:run-1", "researcher:run-2")) == "researcher"

def test_owner_is_still_the_worker_when_it_becomes_a_full_agent_graph():
    """worker 换成真 agent 图后链长 3，最后一段是 "model" / "tools" —— 取最后一段
    会让**所有专家正文都不再匹配 worker 名、被静默过滤掉**，用户对着空回答等。
    """
    assert _owner_of(("team:run-1", "researcher:run-2", "model:run-3")) == "researcher"
    assert _owner_of(("team:run-1", "researcher:run-2", "tools:run-3")) == "researcher"

def test_owner_of_the_supervisor_at_any_depth():
    """总指挥内部同样是 react agent（节点名 agent），各层都不能被误判成 worker。"""
    assert _owner_of(("team:run-1", "supervisor:run-2")) == "supervisor"
    assert _owner_of(("team:run-1", "supervisor:run-2", "agent:run-3")) == "supervisor"
    assert _owner_of(("team:run-1", "supervisor:run-2", "tools:run-3")) == "supervisor"

def test_expert_body_survives_a_deep_worker_path():
    """端到端落点：更深那条路径也要把正文放行（上面几条纯函数断言的实际后果）。"""
    events = asyncio.run(_collect([
        (("team:run-1", "researcher:run-2", "model:run-3"), "messages", (_Msg(content="专家正文"), {})),
    ]))
    assert _text(events) == "专家正文", f"专家正文被过滤掉了: {_text(events)!r}"

def test_supervisor_body_stays_hidden_in_a_deep_path():
    """总指挥换深一层后也不能漏出来 —— 它的收尾话是要丢掉的那一份。"""
    events = asyncio.run(_collect([
        (("team:run-1", "supervisor:run-2", "agent:run-3"), "messages", (_Msg(content="总指挥的收尾话"), {})),
        _sub("正文"),
    ]))
    assert _text(events) == "正文", f"总指挥的话漏进正文: {_text(events)!r}"


# ── 多部分并行分支的归属（真跑才暴露的一类问题）──────────────────────────
# 并行的分支是 `team_node` 里 `asyncio.gather` 直接调起来的，命名空间里**没有专家名** ——
# LangGraph 给并发子调用的第二段是任务序号（实测 `('team', '1')` / `('team', '2')`），
# 而不是串行那条路的 `('team', 'researcher')`。按名字判会把它们整条丢掉：
# 实测复合题里专家跑了 90 秒、调了十几次工具，用户**连一句"正在搜索"都看不到**。

def test_parallel_branch_is_recognized_by_shape_not_by_name():
    """并行分支的名字对不上任何专家，只能按"在团队图里、又不是总指挥、又对不上专家名"认。"""
    assert _is_parallel_branch(("team:abc", "1")) is True
    assert _is_parallel_branch(("team:abc", "2")) is True
    # 串行那条路仍然按名字认，不能被误判成并行
    assert _is_parallel_branch(("team:abc", "researcher")) is False
    assert _is_parallel_branch(("team:abc", "supervisor")) is False
    # 团队图自己那一条不算
    assert _is_parallel_branch(("team:abc",)) is False
    # 别的子图（记忆）不能混进来
    assert _is_parallel_branch(("memory_creator:q",)) is False
    assert _is_parallel_branch(()) is False


def test_parallel_branch_progress_reaches_the_user():
    """并行分支的**进度**要放行 —— 正文可以压，但"正在联网搜索…"是唯一证明还在干活的东西。"""
    events = asyncio.run(_collect([
        (("team:run-1", "1"), "messages", (_Msg(content="", tool_call_chunks=[
            {"name": "search_web", "id": "t1", "args": ""}]), {})),
    ]))
    kinds = [k for ev in events for k in ev]
    assert "status" in kinds, f"并行分支的进度被吞了: {events}"


def test_parallel_branch_body_is_suppressed():
    """并行分支的**正文**要压掉：那条路只可能是多部分，用户等的是合成本。

    这也是多部分唯一可靠的判据 —— `declare_parts` 那句回执进不了流（它是工具返回的
    `Command.update` 里的消息，消息流不发 Command 的 update），所以按 `declared_parts`
    判永远判不出来。
    """
    events = asyncio.run(_collect([
        (("team:run-1", "1"), "messages", (_Msg(content="专家半成品正文"), {})),
    ]))
    assert _text(events) == "", f"多部分的专家半成品漏给了用户: {_text(events)!r}"
