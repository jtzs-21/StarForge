"""上下文预算、角色边界、摘要容错与专家交接的离线回归。"""

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from starforge.config import settings
from starforge.orchestration import multiagent as m
from starforge.orchestration.context import (
    conversation_turns, reference_block, select_history,
    select_memory, select_profiles, summary_chunks,
)
from starforge.orchestration.runcontext import TeamContext


def test_recent_question_and_answer_stay_together_under_budget():
    conversation = [part for i in range(8)
                    for part in (f"用户：第{i}个问题", f"助手：第{i}个答案" + "详细" * 25)]
    selected = select_history("已确定地点为上海", conversation,
                              limit=230, summary_limit=60)
    assert len(selected.text) <= 230
    assert "地点为上海" in selected.text
    assert "用户：第7个问题" in selected.text and "助手：第7个答案" in selected.text
    assert "第0个问题" not in selected.text
    assert selected.omitted > 0
    assert conversation[0] == "用户：第0个问题"


def test_a_single_huge_answer_keeps_its_question_and_marks_excerpt():
    selected = select_history("", ["用户：木星数据？", "助手：首部" + "长" * 3000 + "尾部来源"],
                              limit=300, summary_limit=60)
    assert len(selected.text) <= 300
    assert "用户：木星数据？" in selected.text
    assert "助手：首部" in selected.text and "尾部来源" in selected.text
    assert "节选" in selected.text


def test_memory_selection_skips_oversize_items_without_corrupting_facts():
    large = "- 太长的资料：" + "长" * 2000
    fact = "- [木星] 直径 142984 km；来源 https://science.nasa.gov/jupiter/"
    selected = select_memory(large + "\n" + fact + "\n" + fact, limit=180)
    assert selected.text == fact
    assert selected.omitted == 1
    assert len(selected.text) <= 180


def test_fallback_prefers_the_current_subtask_and_keeps_multiline_sources():
    text = ("- 月球记忆：月球有环形山\n"
            "- 木星大红斑：东西约 14000 km\n  来源：https://example.com/red-spot\n"
            "- 地球记忆：地球有海洋")
    selected = select_memory(text, limit=200, query="木星大红斑的尺寸", max_items=1)
    assert selected.text.startswith("- 木星大红斑")
    assert "14000 km" in selected.text and "https://example.com/red-spot" in selected.text


def test_wrapped_external_data_is_never_cut_inside_its_boundary():
    block = reference_block("搜索正文" * 50, "search_cache")
    selected = select_memory("- 木星自转快\n\n" + block, limit=80)
    assert selected.text == "- 木星自转快"
    assert "<untrusted_data" not in selected.text
    assert "</untrusted_data" not in selected.text
    assert selected.omitted > 0
    assert reference_block("固定内容", "history") == reference_block("固定内容", "history")


def test_profile_fields_are_whole_and_deduplicated():
    profile = [{"key": "设备", "value": "80mm 折射镜"},
               {"key": "偏好", "value": "长" * 100},
               {"key": "设备", "value": "80mm 折射镜"}]
    selected = select_profiles(profile, limit=40)
    assert selected.text == "设备=80mm 折射镜"
    assert selected.omitted == 2


def test_chat_separates_rules_history_and_the_current_user_message(monkeypatch):
    monkeypatch.setattr(m, "_today_text", lambda: "")
    state = {"request": "只回答当前问题", "user_id": "alice", "profiles": [],
             "conversation": ["用户：先前问题", "助手：先前答案"],
             "memory_text": "- 相关背景"}
    messages = m._prefix_chat(state, False)
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[-1], HumanMessage)
    assert messages[-1].content == "只回答当前问题"
    assert "只回答当前问题" not in messages[0].content
    assert 'source="conversation_history"' in messages[0].content
    assert 'source="long_term_memory"' in messages[0].content


def test_worker_receives_scoped_profile_but_no_full_team_transcript(monkeypatch):
    seen = {}

    class Probe:
        async def ainvoke(self, state, **kwargs):
            seen.update(state)
            return {"messages": [AIMessage(content="ok")]}

    monkeypatch.setitem(m._TEAM_WORKERS, "researcher", Probe())
    ctx = TeamContext(user_id="alice", profiles=[{"key": "设备", "value": "80mm"}],
                      summary="团队摘要", conversation=("用户：旧问题", "助手：旧答案"))
    result = asyncio.run(m._run_expert("researcher", "自包含任务", "- 选中的背景", ctx))
    assert result == "ok"
    assert seen["user_id"] == "alice"
    assert seen["profiles"] == ctx.profiles
    assert seen["task"] == "自包含任务"
    assert "conversation" not in seen and "summary" not in seen


def test_chat_worker_keeps_reference_history_for_followups(monkeypatch):
    seen = {}

    class Probe:
        async def ainvoke(self, state, **kwargs):
            seen.update(state)
            return {"messages": [AIMessage(content="ok")]}

    monkeypatch.setitem(m._TEAM_WORKERS, "chatbot", Probe())
    ctx = TeamContext(user_id="alice", summary="用户关心木星",
                      conversation=("用户：木星多大", "助手：木星很大"))
    asyncio.run(m._run_expert("chatbot", "刚才说的是什么", ctx=ctx))
    assert seen["summary"] == ctx.summary
    assert seen["conversation"] == list(ctx.conversation)


def test_oversize_handoff_does_not_enable_the_memory_variant(monkeypatch):
    seen = {}

    class Probe:
        async def ainvoke(self, state, **kwargs):
            seen.update(state)
            return {"messages": [AIMessage(content="ok")]}

    monkeypatch.setitem(m._TEAM_WORKERS, "researcher", Probe())
    monkeypatch.setattr(settings, "context_handoff_chars", 1000)
    ctx = TeamContext(user_id="alice", memory_mode=True)
    asyncio.run(m._run_expert("researcher", "查木星", "- " + "长" * 2000, ctx))
    assert seen["memory_text"] == ""
    assert seen["memory_high"] is False


def test_volume_can_trigger_compaction_before_ten_turns(monkeypatch):
    seen = []
    monkeypatch.setattr(settings, "context_summary_trigger_chars", 2000)

    class Summarizer:
        async def ainvoke(self, messages):
            seen.append(messages)
            return SimpleNamespace(content="目标：木星；未解决：核实最新尺寸；地点：上海")

    monkeypatch.setattr(m, "_build_llm", lambda **kw: Summarizer())
    conv = ["用户：旧问题", "助手：" + "旧资料" * 1000,
            "用户：最近问题一", "助手：最近答案一", "用户：最近问题二", "助手：最近答案二"]
    state = m.AgentState(conversation=conv)
    out = asyncio.run(m.summarize_node(state))
    assert out["conversation"].value == conv[-4:]
    assert "未解决" in out["summary"]
    assert len(seen) == 1
    assert "最近问题" not in seen[0][-1].content
    assert "来源URL" in seen[0][0].content
    assert state.conversation == conv


def test_compaction_is_batched_and_never_drops_history_on_partial_failure(monkeypatch):
    prompts = []
    monkeypatch.setattr(settings, "context_summary_input_chars", 8000)
    monkeypatch.setattr(settings, "context_summary_trigger_chars", 2000)

    class Summarizer:
        async def ainvoke(self, messages):
            prompts.append(messages)
            if len(prompts) == 2:
                raise RuntimeError("暂时失败")
            return SimpleNamespace(content="阶段摘要")

    monkeypatch.setattr(m, "_build_llm", lambda **kw: Summarizer())
    conv = ["用户：旧问题", "助手：" + "长" * 15000,
            "用户：最近一", "助手：回答一", "用户：最近二", "助手：回答二"]
    state = m.AgentState(summary="原摘要", conversation=conv)
    assert asyncio.run(m.summarize_node(state)) == {}
    assert len(prompts) == 2
    assert all(sum(len(message.content) for message in prompt) <= 8000 for prompt in prompts)
    assert state.summary == "原摘要" and state.conversation == conv


def test_summary_batches_cover_the_original_text_without_loss():
    conversation = ["用户：长问题" * 30, "助手：长答案" * 50]
    chunks = summary_chunks(conversation, limit=90)
    assert all(len(chunk) <= 90 for chunk in chunks)
    assert "".join(chunks) == "\n".join(conversation)
    assert len(conversation_turns(conversation)) == 1


def test_empty_summary_response_preserves_the_original_history(monkeypatch):
    class Summarizer:
        async def ainvoke(self, messages):
            return SimpleNamespace(content=" ")

    monkeypatch.setattr(m, "_build_llm", lambda **kw: Summarizer())
    conv = [part for i in range(10) for part in (f"用户：问题{i}", f"助手：答案{i}")]
    state = m.AgentState(conversation=conv)
    assert asyncio.run(m.summarize_node(state)) == {}
    assert state.conversation == conv


def test_context_events_contain_counts_without_raw_content(monkeypatch):
    events = []
    monkeypatch.setattr(m, "log_event", lambda event, **fields: events.append((event, fields)))
    m._memory_context({"memory_text": "- 私有内容", "request_id": "r", "thread_id": "t"})
    assert events[0][0] == "context_selection"
    fields = events[0][1]
    assert fields["input_chars"] == len("- 私有内容")
    assert fields["request_id"] == "r" and fields["thread_id"] == "t"
    assert "私有内容" not in str(fields)
