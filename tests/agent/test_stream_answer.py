"""SSE 流式的过滤规则（全部离线，用假图喂事件，不调 LLM）。"""
import asyncio

from starforge.orchestration.multiagent import _owner_of, stream_answer

class _Msg:
    def __init__(self, content="", type="AIMessageChunk", tool_call_chunks=None,
                 usage_metadata=None, additional_kwargs=None, content_blocks=None):
        self.content = content
        self.type = type
        self.tool_call_chunks = tool_call_chunks or []
        self.tool_calls = []
        self.usage_metadata = usage_metadata
        # 思考增量（DeepSeek reasoning_content）就住在里面 —— 真消息必有此字段，
        # 桩上省了它，生产代码一访问就是 AttributeError（而且会被流式的
        # `except Exception: continue` 吞掉，测试还不会红）。
        self.additional_kwargs = additional_kwargs or {}
        # 生产代码从 `content_blocks` 取正文与思考（换 provider 也不用改）；真消息
        # 总有这个属性，桩必须给，且要按真消息的规则归一化，否则测的不是那条路。
        if content_blocks is not None:
            self.content_blocks = content_blocks
        else:
            blocks = []
            reasoning = self.additional_kwargs.get("reasoning_content")
            if reasoning:
                blocks.append({"type": "reasoning", "reasoning": reasoning})
            if isinstance(content, str):
                if content:
                    blocks.append({"type": "text", "text": content})
            elif content:
                blocks.extend(content)
            self.content_blocks = blocks

class _FakeGraph:
    """只实现 stream_answer 用到的两个方法。"""

    def __init__(self, events, final=None):
        self._events = events
        self._final = final or {}
        self.kwargs = None

    async def astream(self, turn, **kw):
        # 真图用 messages/custom/checkpoints + version="v2"，产出
        # {"type","ns","data"}；假图照同样形状喂，否则测的不是真代码那条路。
        # 用例里仍允许写旧的 `(ns, mode, payload)` / `(ns, payload)` 元组，
        # 这里统一转成 v2 的 part —— 生产代码只见到 part。
        self.kwargs = kw
        for e in self._events:
            yield _to_part(e)
        if self._final:
            self._final = {"request_id": turn["request_id"], **self._final}
            yield _part((), "checkpoints", {
                "values": self._final, "next": (), "config": kw["config"],
            })

    async def aget_state(self, config):
        return type("S", (), {"values": self._final, "next": ()})()

def _to_part(e):
    """旧式事件元组 → v2 `StreamPart`；已是 part 就原样返回。"""
    if isinstance(e, dict):
        return e
    if len(e) == 3:
        ns, mode, data = e
        return {"type": mode, "ns": ns, "data": data}
    ns, data = e
    return {"type": "messages", "ns": ns, "data": data}

def _part(ns, type, data):
    """一条 v2 `StreamPart`。"""
    return {"type": type, "ns": ns, "data": data}

def _sub(content, node="researcher"):
    """一条子图消息事件。"""
    return _part((f"{node}:run-1",), "messages", (_Msg(content=content), {"langgraph_node": node}))

def _main(content, node):
    """一条主图消息事件（ns 为空）。"""
    return _part((), "messages", (_Msg(content=content), {"langgraph_node": node}))

def _progress(name, path=("researcher:run-1",), content=None):
    """一条**进度自定义事件** —— 由中间件 `emit_progress` 发出，与路径形状无关。"""
    if content is None:
        return _part(path, "custom", {"progress": "tool_start", "name": name})
    return _part(path, "custom", {"progress": "tool_result", "name": name, "content": content})

async def _collect(events, final=None, request="问题"):
    out = []
    async for ev in stream_answer(request, thread_id="t",
                                  graph=_FakeGraph(events, final)):
        out.append(ev)
    return out


def test_final_frame_preserves_the_original_question_for_automatic_title():
    events = asyncio.run(_collect([], final={"answer": "正文", "session_title": "木星的卫星",
                                            "session_title_source": "介绍木星的卫星"}))
    assert events[-1]["done"] is True
    assert events[-1]["title"] == "木星的卫星"
    assert events[-1]["title_source"] == "介绍木星的卫星"

def _text(events):
    return "".join(ev["delta"] for ev in events if ev.get("delta"))


def test_projection_flushes_held_text_before_terminal_error():
    from starforge.orchestration.answer_stream import answer_frames

    error = {"error": "会话存储暂不可用，请稍后重试", "outcome": "unknown", "request_id": "r"}

    async def parts():
        yield _sub("短正文")
        yield _part((), "messages", None)  # 一条无法投影的事件不应打断其余帧。
        yield _progress("search_web", content="- 合成资料")
        yield _part((), "error", error)

    async def collect():
        return [frame async for frame in answer_frames(
            parts(), request="问题", request_id="r", thread_id="t", started_at=0,
            worker_names={"researcher"}, worker_tool_names={"transfer_to_researcher"},
        )]

    assert asyncio.run(collect()) == [
        {"status": "正在分析你的问题…"},
        {"tool_result": {"id": "", "name": "search_web", "label": "联网搜索",
                         "ok": True, "summary": "找到 1 条资料"}},
        {"delta": "短正文"},
        error,
    ]


def test_astream_asks_for_the_typed_v2_parts_and_exit_durability():
    """必须显式要 v2 一致形状 + 结束时才落 checkpoint（默认每个 superstep 都写）。"""
    from starforge.orchestration.multiagent import DURABILITY

    g = _FakeGraph([_sub("正文")])
    asyncio.run(_drain(g))
    assert g.kwargs["version"] == "v2", g.kwargs
    assert g.kwargs["durability"] == DURABILITY == "exit", g.kwargs
    assert g.kwargs["subgraphs"] is True, g.kwargs


async def _drain(graph):
    """跑一遍真 stream_answer，只为让假图记下它收到的 kwargs。"""
    from starforge.orchestration.multiagent import stream_answer
    async for _ in stream_answer("问题", thread_id="t", graph=graph):
        pass

def test_midanswer_common_words_are_not_dropped():
    """正文中间的「正在」这类词不能被删（删了用户看到残句且无提示）。"""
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
    """过滤只作用于每条路径的第一个块 —— 代价是跨多个块的过程话（"我来" + "搜索"）"""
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
    """主图上除 compose 外的节点输出都不进正文。"""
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
    """工具**开始**推一条进度提示，正文不受影响。"""
    events = asyncio.run(_collect([_progress("search_web"), _sub("正文")]))
    assert any("搜索" in (ev.get("status") or "") for ev in events), f"没有搜索进度提示: {events}"
    assert _text(events) == "正文"


def test_one_tool_call_yields_exactly_one_status():
    """一次工具调用只推一条进度。"""
    events = asyncio.run(_collect([_progress("search_web")]))
    assert sum(1 for ev in events if "搜索" in (ev.get("status") or "")) == 1, f"{events}"


def test_parallel_tool_progress_preserves_call_identity():
    events = asyncio.run(_collect([
        _part(("researcher:1",), "custom", {
            "progress": "tool_start", "name": "search_web", "id": "call-a",
        }),
        _part(("researcher:1",), "custom", {
            "progress": "tool_result", "name": "search_web", "id": "call-a", "content": "- 资料",
        }),
    ]))
    start = next(ev["tool_start"] for ev in events if "tool_start" in ev)
    result = next(ev["tool_result"] for ev in events if "tool_result" in ev)
    assert start["id"] == result["id"] == "call-a"
    assert start["label"] == "联网搜索"
    assert result["ok"] is True


def test_tool_exception_progress_is_failed_without_leaking_details():
    events = asyncio.run(_collect([
        _part(("researcher:1",), "custom", {
            "progress": "tool_result", "name": "fetch_web_page", "id": "call-b", "ok": False,
        }),
    ]))
    result = next(ev["tool_result"] for ev in events if "tool_result" in ev)
    assert result["ok"] is False
    assert result["id"] == "call-b"
    assert result["summary"] == "失败"

# ── 多部分请求：中间专家正文压制，只流合成答案 ──────────────────────────
#
# **真实形状是实测出来的**（迁移到 subagents pattern 之后变了）：
#
# | 场景 | path | 归属怎么判 |
# |---|---|---|
# | 串行专家 | `('team:x', 'tools:<tool_call_id>')` | 专家是被总指挥**当工具**调起来的，路径里没有专家名，只能读 metadata 的 `lc_agent_name` |
# | 总指挥自己 | `('team:x',)` | metadata `lc_agent_name == 'supervisor'` |
# | 并行分支 | `('team:x', '1')` / `'2'` | 同一轮里总指挥发了多个交接工具，运行时并行执行，第二段是分支序号 |
# | 专家产出回流 | `('team:x',)` + `node == 'tools'` | 与流式正文**同一份内容**，不滤就重复一次 |

def _dispatch(n=2, style="chunks"):
    """总指挥**这一轮发了 n 个交接工具**。

    默认按**真实流式的形状**发：工具调用以 `tool_call_chunks` 分片到达，
    `tool_calls` 要等参数收全才填（线上中间稿漏出去就是只看 `tool_calls` 造成的）。
    `style="final"` 模拟收全后的完整消息。
    """
    m = _Msg(content="")
    workers = ["researcher", "observer", "data_researcher"][:n]
    calls = [{"name": f"transfer_to_{w}", "args": {}, "id": f"c{i}", "index": i}
             for i, w in enumerate(workers)]
    if style == "final":
        m.tool_calls = [{**c, "args": {"task": "任务"}, "type": "tool_call"} for c in calls]
    else:
        m.tool_call_chunks = [{**c, "type": "tool_call_chunk"} for c in calls]
    return (("team:run-1",), "messages",
            (m, {"langgraph_node": "model", "lc_agent_name": "supervisor"}))

def _sup_node(content, node="model"):
    """总指挥自己的一条消息（路由话或收尾）—— 一律不给用户看。"""
    return (("team:run-1",), "messages",
            (_Msg(content=content), {"langgraph_node": node, "lc_agent_name": "supervisor"}))

def _expert(content, node="researcher"):
    """一条**专家的流式正文**。专家名只在 metadata 里（路径第二段是工具调用 id）。"""
    return (("team:run-1", "tools:run-3"), "messages",
            (_Msg(content=content), {"langgraph_node": "model", "lc_agent_name": node}))

def _expert_echo(content):
    """专家的产出回填成 `ToolMessage`（`node == 'tools'`）—— **和上面是同一份正文**。"""
    return (("team:run-1",), "messages",
            (_Msg(content=content, type="tool"),
             {"langgraph_node": "tools", "lc_agent_name": "supervisor"}))

def _think(text, node="researcher"):
    """一条**专家的思考增量**。"""
    return (("team:run-1", "tools:run-3"), "messages",
            (_Msg(content="", additional_kwargs={"reasoning_content": text}),
             {"langgraph_node": "model", "lc_agent_name": node}))

def _compose(content):
    return _main(content, "compose")


def _handoff_result(name="researcher"):
    """专家的产出回流成 ToolMessage —— `_handoff_done` 靠它数"已派了几位"。"""
    m = _Msg(content="产出", type="tool")
    m.name = f"transfer_to_{name}"
    m.tool_call_id = "c9"
    return (("team:run-1", "tools:run-3"), "messages",
            (m, {"langgraph_node": "tools", "lc_agent_name": name}))


def test_a_single_handoff_streams_and_never_resets():
    """单部分请求：正文照常逐字流，不发 reset（用户不用等，也不用看内容被清掉）。"""
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("研究员的正常报告正文"),
    ]))
    assert not any(ev.get("reset") for ev in events), events
    assert _text(events) == "研究员的正常报告正文", f"{_text(events)!r}"


def test_serial_compound_resets_the_draft_before_the_final_answer():
    """串行复合题：第一份正文先流出去，发现还要派第二位就 reset 清掉，再流最终答案。

    这是"既要逐字流、又不让中间稿留在屏幕上"的唯一做法 —— 前端本来就有 reset 能力。
    """
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("第一份中间稿"),
        _handoff_result(),
        _dispatch(1),                      # 第二轮派活 → 说明这是复合题
        _expert("第二份中间稿", node="observer"),
        _compose("合成后的最终答案"),
    ]))
    idx = next((i for i, ev in enumerate(events) if ev.get("reset")), None)
    assert idx is not None, f"没有 reset 帧，中间稿会留在屏幕上: {events}"
    after = "".join(ev["delta"] for ev in events[idx:] if "delta" in ev)
    assert after == "合成后的最终答案", f"reset 之后还在流中间稿: {after!r}"


def test_parallel_compound_is_suppressed_from_the_very_first_dispatch():
    """一轮派两位 → 从派活那一帧起就压住，正文只有最终答案，**不需要 reset**。

    （reset 是给"串行、跑到一半才发现是复合"准备的兜底；能提前压住就不该闪一下再清。）
    """
    events = asyncio.run(_collect([
        _dispatch(2),
        _expert("第一位中间稿"),
        _expert("第二位中间稿", node="observer"),
        _compose("合成后的最终答案"),
    ]))
    assert not any(ev.get("reset") for ev in events), f"不该再发 reset: {events}"
    assert _text(events) == "合成后的最终答案", _text(events)


def test_multi_part_hides_expert_bodies():
    """多部分请求：各专家的半成品正文一律不流，用户只看到末尾合成的**一份**答案。"""
    events = asyncio.run(_collect([
        _dispatch(2),
        _expert("这是研究员的半成品正文"),
        _expert("这是观星专家的半成品正文", node="observer"),
        _compose("合成后的最终答案"),
    ]))
    assert _text(events) == "合成后的最终答案", f"中间正文漏出去了: {_text(events)!r}"


def test_multi_part_announces_part_count():
    """多部分请求推一条汇总进度（中间正文被压，用户全靠这条知道进度）。"""
    events = asyncio.run(_collect([_dispatch(2), _expert("半成品"), _compose("合成")]))
    assert any("2 个部分" in (ev.get("status") or "") for ev in events), f"{events}"


def test_multi_part_keeps_tool_progress_during_the_run():
    """压制只针对正文：工具进度与结果帧照常放行 —— 依次处理期间用户全靠它们知道还在干活。"""
    events = asyncio.run(_collect([
        _dispatch(2),
        _tool_event("search_web", "- 标题: https://a\n摘要"),
        _expert("半成品正文"),
    ]))
    assert any(ev.get("tool_result") for ev in events), f"工具结果帧被压掉了: {events}"
    assert _text(events) == "", f"半成品正文漏了: {_text(events)!r}"


def test_supervisor_own_messages_never_reach_the_user():
    """总指挥的话一律不放行 —— 最终答案由 compose 组装，它写的那份是要丢掉的那份。"""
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


def test_a_single_tool_call_still_streams_expert_body():
    """只发 1 个交接工具时不压制 —— 判据是 tool_call 数 >1。"""
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("研究员的正常报告正文"),
    ]))
    assert _text(events) == "研究员的正常报告正文", f"单部分被误压制: {_text(events)!r}"


def test_a_prefix_node_before_dispatch_does_not_lock_in_single_part():
    """supervisor 之前还有出 LLM 的主图节点（summarize 轮满 10 才跑）。"""
    events = asyncio.run(_collect([
        _main("这是压缩后的对话摘要", "summarize"),
        _dispatch(2),
        _expert("这是研究员的半成品正文"),
        _compose("合成后的最终答案"),
    ]))
    assert _text(events) == "合成后的最终答案", f"前置节点把判定钉死了: {_text(events)!r}"


# ── 工具结果帧 ─────────────────────────────────────────────────────────────

def _tool_event(name, content, node="researcher"):
    """工具**结束**的进度事件（与真图同形状：走 custom 模式）。"""
    return _progress(name, path=(f"{node}:run-1",), content=content)

def test_tool_result_frame_reports_success():
    """工具跑完要报结果（只报进行中会让搜索失败不可见）。"""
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
    """用量挂在内容为空的块上也要发帧（必须先于跳过处理）。"""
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
        yield _to_part(_sub("第一块"))
        await asyncio.sleep(0.06)
        yield _to_part(_usage_event(**_USAGE))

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
    """第二轮模型耗时不能把工具耗时算进去（要重置计时起点）。"""
    class _GraphWithSlowTool:
        async def astream(self, *a, **kw):
            yield _to_part(_sub("第一轮模型输出"))
            yield _to_part(_usage_event(**_USAGE))
            yield _tool_event("search_web", "- 标题: https://a\n摘要")
            await asyncio.sleep(0.15)          # 假装工具跑了 150ms
            yield _to_part(_sub("第二轮模型输出"))
            yield _to_part(_usage_event(**_USAGE))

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
        yield _to_part(_sub("我先搜三个方向"))
        yield _to_part(_usage_event(**_USAGE))          # 模型出完 → 三个工具同时被派发
        await asyncio.sleep(0.10)
        yield _tool_event("search_web", "- 标题: https://a\n摘要")
        await asyncio.sleep(0.10)
        yield _to_part(_tool_event("fetch_web_page", "正文"))
        await asyncio.sleep(0.05)
        yield _to_part(_tool_event("get_asteroid_data", "数据"))
        yield _to_part(_sub("搜完了，我来汇总"))
        yield _to_part(_usage_event(**_USAGE))          # 又轮到模型 → 这一批到此结束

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
    """并行的一批工具只报**一段**墙钟时间。"""
    events = _run(_GraphWithParallelTools())
    spans = [ev["tool_time"] for ev in events if "tool_time" in ev]
    assert len(spans) == 1, f"一批工具报了 {len(spans)} 段时间，应当只有一段: {spans}"
    assert 200 <= spans[0] < 600, f"这一批实际约 250ms，报成了 {spans[0]}ms"

def test_last_batch_is_still_reported_when_no_model_call_follows():
    """工具跑完这轮就结束时，这段耗时不能丢（正常路径由下一次模型调用结账）。"""

    class _GraphEndingOnTools:
        async def astream(self, *a, **kw):
            yield _to_part(_sub("先出模型"))
            yield _to_part(_usage_event(**_USAGE))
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

def test_owner_is_read_from_metadata_not_from_the_namespace():
    """**主判据**：归属读 metadata 的 `lc_agent_name`。"""
    assert _owner_of(("team:run-1", "tools:run-2"),
                     {"lc_agent_name": "researcher"}) == "researcher"
    # 再深几层也一样 —— metadata 与嵌套层级无关
    assert _owner_of(("team:run-1", "tools:run-2", "model:run-3"),
                     {"lc_agent_name": "observer"}) == "observer"

def test_owner_falls_back_to_the_namespace_without_metadata():
    """metadata 里没有 `lc_agent_name` 时退回命名空间那条路（测试里手搓的事件就是这样）。"""
    assert _owner_of(("team:run-1", "researcher:run-2")) == "researcher"
    assert _owner_of(("team:run-1", "supervisor:run-2", "agent:run-3")) == "supervisor"

def test_expert_body_survives_a_deep_worker_path():
    """端到端落点：专家的流式正文要放行（上面几条纯函数断言的实际后果）。"""
    events = asyncio.run(_collect([_expert("专家正文")]))
    assert _text(events) == "专家正文", f"专家正文被过滤掉了: {_text(events)!r}"

def test_expert_output_echo_does_not_stream_twice():
    """**回归闸**：专家的产出会以**两条**消息走过流。"""
    events = asyncio.run(_collect([
        _expert("研究员报告正文"),
        _expert_echo("研究员报告正文"),
    ]))
    assert _text(events) == "研究员报告正文", f"专家正文被重复流出了: {_text(events)!r}"

def test_supervisor_body_stays_hidden():
    """总指挥自己的话一律不漏出来 —— 它的收尾话是要丢掉的那一份（最终答案由 compose 给）。"""
    events = asyncio.run(_collect([
        _sup_node("总指挥的收尾话"),
        _sub("正文"),
    ]))
    assert _text(events) == "正文", f"总指挥的话漏进正文: {_text(events)!r}"


# ── 多部分请求的压制（真跑才暴露的一类问题）──────────────────────────────
# 并行与串行两条路的 namespace **长得一样**（实测都是 `('team:x', 'tools:y')`），
# 按路形状分不出来也不需要分：压制只认「这一轮实际要几个部分」这条判据。

def test_parallel_dispatch_suppresses_body_from_the_first_frame():
    """一轮派两位 → 从派活那一帧起就压住，专家半成品一个字都不流。"""
    events = asyncio.run(_collect([
        _dispatch(2),
        _sub("第一位半成品"),
        _sub("第二位半成品", node="observer"),
        _compose("合成后的最终答案"),
    ]))
    assert _text(events) == "合成后的最终答案", f"中间正文漏出去了: {_text(events)!r}"


def test_parallel_branch_progress_reaches_the_user():
    """多部分期间**进度**要放行 —— "正在联网搜索…"是唯一证明还在干活的东西。"""
    events = asyncio.run(_collect([
        _dispatch(2),
        _progress("search_web", path=("team:run-1", "tools:run-3")),
    ]))
    kinds = [k for ev in events for k in ev]
    assert "status" in kinds, f"多部分的进度被吞了: {events}"


def test_parallel_branch_body_is_suppressed():
    """多部分的专家**正文**要压掉：用户等的是末尾合成本。"""
    events = asyncio.run(_collect([
        _dispatch(2),
        _sub("专家半成品正文"),
    ]))
    assert _text(events) == "", f"多部分的专家半成品漏给了用户: {_text(events)!r}"


# ============================================================
# 思考帧（DeepSeek reasoning_content）
# ============================================================

def test_thinking_frame_streams_before_answer():
    """思考帧在正文之前流出，且**不混进 delta** —— 内容为空的思考块只有这条路径能救。"""
    events = asyncio.run(_collect([_think("先核对近十年的观测记录"), _expert("正文")]))
    ths = [i for i, ev in enumerate(events) if ev.get("thinking")]
    ds = [i for i, ev in enumerate(events) if ev.get("delta")]
    assert ths and ds and ths[0] < ds[0], f"思考帧顺序不对: {events}"
    assert "先核对" not in _text(events), "思考内容混进了正文"


def test_thinking_is_read_from_standard_blocks_not_a_provider_field():
    """思考从 `content_blocks` 取 —— 换 provider 不该让思考气泡静默失效。

    真消息的 `content_blocks` 由库里归一化（各家的私有字段都进得来）；
    这里给一条**只有标准块、没有 reasoning_content** 的消息。
    """
    m = _Msg(content="", content_blocks=[{"type": "reasoning", "reasoning": "标准块里的思考"}])
    events = asyncio.run(_collect([
        (("team:run-1", "tools:run-3"), "messages",
         (m, {"langgraph_node": "model", "lc_agent_name": "researcher"})),
    ]))
    assert [e["thinking"] for e in events if e.get("thinking")] == ["标准块里的思考"], events


def test_text_is_read_from_standard_blocks_not_a_provider_field():
    """正文同理：只有标准 text 块时也要流出来（不能因为 content 是 list 就丢字）。"""
    m = _Msg(content=[{"type": "text", "text": "标准块里的正文"}],
             content_blocks=[{"type": "text", "text": "标准块里的正文"}])
    events = asyncio.run(_collect([
        (("team:run-1", "tools:run-3"), "messages",
         (m, {"langgraph_node": "model", "lc_agent_name": "researcher"})),
    ]))
    assert _text(events) == "标准块里的正文", f"正文丢了: {_text(events)!r}"


def test_chunk_with_thinking_and_content_yields_both():
    """同一 chunk 两样都有：必须是**两次 yield**（先思考后正文）。"""
    ev = (("team:run-1", "tools:run-3"), "messages",
          (_Msg(content="最终答案", additional_kwargs={"reasoning_content": "草稿"}),
           {"langgraph_node": "model", "lc_agent_name": "researcher"}))
    events = asyncio.run(_collect([ev]))
    assert _text(events) == "最终答案", f"正文丢了: {events}"
    assert any(e.get("thinking") == "草稿" for e in events), f"思考丢了: {events}"


def test_multi_part_still_streams_thinking():
    """多部分只压**正文**，思考帧照常放行 —— 与 status / 工具行同一条规则。"""
    events = asyncio.run(_collect([
        _dispatch(2),
        _think("中间这个专家的推理"),
        _expert("这是半成品正文"),
        _compose("合成答案"),
    ]))
    assert any(e.get("thinking") for e in events), f"思考帧被多部分压制吞掉了: {events}"
    assert _text(events) == "合成答案"


def test_thinking_does_not_consume_process_text_check():
    """思考不许写脏 `_lead_done`。"""
    events = asyncio.run(_collect([
        _think("我来分析一下这个问题"),
        _sub("我来搜索一下"),
        _sub("正文"),
    ]))
    assert _text(events) == "正文", f"首块过程话漏出去了: {_text(events)!r}"


def test_memory_subagent_thinking_is_excluded():
    """记忆子 agent 的思考同样永不放行 —— 思考提取必须在那四层过滤**之后**。"""
    events = asyncio.run(_collect([
        (("memory_creator:run-1",), "messages",
         (_Msg(content="", additional_kwargs={"reasoning_content": "这条要不要存"}),
          {"langgraph_node": "model"})),
        _sub("正文"),
    ]))
    assert not any(e.get("thinking") for e in events), f"记忆子 agent 的思考漏出去了: {events}"


def test_supervisor_thinking_never_reaches_the_user():
    """总指挥的思考（派给谁、怎么拆）不给用户看，与它的正文同一待遇。"""
    events = asyncio.run(_collect([
        (("team:run-1",), "messages",
         (_Msg(content="", additional_kwargs={"reasoning_content": "这个该派给研究员"}),
          {"langgraph_node": "model", "lc_agent_name": "supervisor"})),
    ]))
    assert not any(e.get("thinking") for e in events), f"总指挥的思考漏出去了: {events}"


def test_main_graph_thinking_is_not_emitted():
    """主图分支不加思考提取 —— 那些节点全部 thinking=False，加了就是死代码。"""
    m = _Msg(content="", additional_kwargs={"reasoning_content": "怎么把答案拼起来"})
    events = asyncio.run(_collect([((), "messages", (m, {"langgraph_node": "compose"}))]))
    assert not any(e.get("thinking") for e in events), events


# ============================================================
# 收尾补发：答案不是从 worker 消息流里产生的情况
# ============================================================

def test_direct_supervisor_answer_is_emitted_from_final_state():
    """总指挥直接回答（没派专家）没有 worker delta —— 必须从最终状态补发，否则前端空白。"""
    events = asyncio.run(_collect([], {"answer": "你的请求里没有说明要查什么，能补充一下吗？"}))
    assert _text(events) == "你的请求里没有说明要查什么，能补充一下吗？", events


def test_final_answer_is_not_duplicated_when_already_streamed():
    """worker 已经流过正文时，收尾不能再把最终答案补一遍。"""
    events = asyncio.run(_collect([_sub("正文")], {"answer": "正文"}))
    assert _text(events) == "正文", events


def test_empty_final_answer_emits_nothing():
    """最终答案为空时保持安静，由 compose 的兜底文案负责。"""
    events = asyncio.run(_collect([], {"answer": ""}))
    assert _text(events) == "", events


# ── 线上漏中间稿的两个真实原因（都有回归用例钉住）────────────────────────

def test_a_second_dispatch_is_detected_from_streaming_chunks():
    """**只靠 `tool_calls` 是看不到派活的。**

    流式下工具调用以 `tool_call_chunks` 分片到达，`tool_calls` 要等参数收全才填。
    线上 reset 从来没触发过、第一批中间稿全漏出去，根因就在这里。
    """
    events = asyncio.run(_collect([
        _dispatch(1),                      # 第一次派活：还不能判复合
        _expert("第一份中间稿"),
        _handoff_result(),
        _dispatch(1),                      # 第二次派活 → 复合
        _expert("第二份中间稿", node="observer"),
        _compose("合成后的最终答案"),
    ]))
    assert any(ev.get("reset") for ev in events), f"第二次派活没被识别: {events}"
    after = "".join(ev["delta"] for ev in events[
        next(i for i, ev in enumerate(events) if ev.get("reset")):] if "delta" in ev)
    assert after == "合成后的最终答案", f"reset 之后还在流中间稿: {after!r}"


def test_a_complete_tool_call_message_is_still_recognised():
    """不流式的模型（一次性返回完整消息）同样要能识别派活。"""
    events = asyncio.run(_collect([
        _dispatch(1, style="final"),
        _expert("第一份中间稿"),
        _handoff_result(),
        _dispatch(1, style="final"),
        _compose("合成后的最终答案"),
    ]))
    assert any(ev.get("reset") for ev in events), events


def test_a_compound_wording_still_streams_but_resets_on_the_second_dispatch():
    """拆句≥2 的请求**仍要逐字流**（预判不压制），发现真复合时用 reset 清掉中间稿。

    旧版预判压制（`_split_queries ≥2` 就压住正文）会害"拆句≥2 但总指挥只派 1 位
    专家"的题整轮无 delta，最后靠收尾一次性补发 —— 用户看到的就是"非流式输出"。
    中间稿改由 reset 清理：先流（保住首字），第二次派活时发 reset。
    """
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("第一份中间稿"),
        _handoff_result(),
        _dispatch(1),                      # 第二次派活 = 这题真是复合
        _expert("第二份中间稿", node="observer"),
        _compose("合成后的最终答案"),
    ], request="看看今日天文图和小行星的数据"))

    assert any("多个部分" in (ev.get("status") or "") for ev in events), events
    idx = next((i for i, ev in enumerate(events) if ev.get("reset")), None)
    assert idx is not None, f"第二次派活没触发 reset，中间稿会留屏上: {events}"
    after = "".join(ev["delta"] for ev in events[idx:] if "delta" in ev)
    assert after == "合成后的最终答案", f"reset 之后还在流中间稿: {after!r}"


def test_compound_wording_with_a_single_expert_still_streams_live():
    """拆句≥2 但只派 1 位专家 → 正文照常逐字流，不能整段补发。"""
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("专家的正常报告正文"),
    ], request="木星大红斑是什么？是谁发现的"))

    assert any("多个部分" in (ev.get("status") or "") for ev in events), events
    assert _text(events) == "专家的正常报告正文", f"正文被误压制: {_text(events)!r}"


def test_a_single_intent_still_streams_live():
    """单意图不能被这条前置判定误伤 —— 首字延迟是刻意保的。"""
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("研究员的正常报告"),
    ], request="今晚在北京几点能看到木星"))

    assert _text(events) == "研究员的正常报告", _text(events)


# ── 首段衬词：不能让"好的"提前把思考气泡关掉 ────────────────────────────────
# 实测（真模型、假搜索、逐块打点）：工具循环里模型常先吐 2 个块（"好的""我先查一下"），
# 前端一收到 delta 就置 hasContent → 思考气泡消失；可它接着又想了 4.7 秒才开写，
# 用户看到的就是"说完 write it 之后干等一大段空白"。这些用例钉住"衬词不进正文"。

def test_a_short_preamble_before_more_thinking_is_dropped():
    """正文只说了两三个字就回去继续想 → 那半句是过程话，不能当"回答开始"。"""
    events = asyncio.run(_collect([
        _think("先看看资料够不够"),
        _expert("好的"),
        _think("", node="researcher"),                 # 思考又来了（空增量也算信号）
        _expert("这就开始写"),
        _think("核对完毕，开始写"),
        _expert("# 木星大红斑\n\n> 太阳系最大的反气旋风暴"),
    ]))
    text = _text(events)
    assert "好的" not in text, f"衬词进了正文: {text!r}"
    assert "这就开始写" not in text, f"过程话进了正文: {text!r}"
    assert text.endswith("# 木星大红斑\n\n> 太阳系最大的反气旋风暴"), text
    # 思考帧照常放行 —— 前端靠它把"还在想"显示出来
    assert sum(1 for e in events if e.get("thinking")) >= 2, events


def test_a_preamble_before_a_tool_call_is_dropped():
    """模型说完半句就去调工具（工具调用分片紧跟着）→ 那半句同样是过程话。"""
    call_chunk = (("team:run-1", "tools:run-3"), "messages",
                  (_Msg(content="", tool_call_chunks=[{"name": "search_web", "id": "t1", "args": ""}]),
                   {"langgraph_node": "model", "lc_agent_name": "researcher"}))
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("我先联网查一下"),
        call_chunk,
        (("team:run-1", "tools:run-3"), "messages",
         (_Msg(content="搜索结果一大段", type="tool"), {"langgraph_node": "tools"})),
        _expert("# 完整报告\n正文"),
    ]))
    text = _text(events)
    assert "我先联网查一下" not in text, f"过程话进了正文: {text!r}"
    assert text == "# 完整报告\n正文", text


def test_a_longer_preamble_is_still_held_and_dropped():
    """十几二十字的"我这就开始写"同样是铺垫 —— 门槛不能只挡两三个字。"""
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("资料都拿到了，我这就开始撰写完整报告"),
        _think("先定结构：摘要、背景、发现。"),
        _expert("# 报告\n正文"),
    ]))
    text = _text(events)
    assert "我这就开始撰写" not in text, f"铺垫进了正文: {text!r}"
    assert text == "# 报告\n正文", text


def test_a_real_opening_is_released_without_waiting_for_a_block_end():
    """真正的开头（标题）要**立刻**放行 —— 攒的只是"太短且没换行"的那一下。"""
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("# 周增十六"),
        _expert("是哪颗星\n\n"),
        _expert("正文"),
    ]))
    assert _text(events) == "# 周增十六是哪颗星\n\n正文", _text(events)


def test_a_held_opening_is_released_before_the_composed_answer():
    """攥着的开头必须在合成答案**之前**放行，否则用户读完后突然又冒出一句。"""
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("短答"),
        _compose("合成后的最终答案"),
    ]))
    assert _text(events) == "短答合成后的最终答案", _text(events)


# ── 健壮性不变量：任何 delta 都不许是"整段" ────────────────────────────────
# 业界模式（BestHub / ChefAI）："流式只管体验，done 管正确性"。
# 服务端的职责是**永不整段输出**；就算漏了，客户端的自愈式收尾也会打字机补完。
# 这条钉住服务端那一半：所有 delta（含收尾补发、评审后缀）都必须是小块。

def test_no_delta_is_ever_a_whole_block():
    """任何一帧 delta 都不能超过 300 字 —— 整段 yield 会让前端一次性重排。

    覆盖三条曾经出过问题的路径：收尾补发、评审后缀、专家正文。
    """
    events = asyncio.run(_collect([
        _dispatch(1),
        _expert("x" * 5000),          # 专家正文很长
        _compose("合成的最终答案"),
    ]))
    sizes = [len(ev["delta"]) for ev in events if "delta" in ev]
    assert sizes, "应当有 delta"
    assert max(sizes) <= 300, f"出现整段帧: {sorted(sizes)[-3:]}"
