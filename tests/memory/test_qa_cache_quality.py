import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from starforge.config import settings
from starforge.core import cache as C
from starforge.orchestration import agents as A
from starforge.orchestration import multiagent as MA
from starforge.orchestration.runcontext import TeamContext
from starforge.sources import memory as M
from starforge.tools import web_tools as W


QUERY = "合成问题"
REPHRASED = "合成改写"
USER = "qa-quality-user"
SEARCH_TEXT = "- 研究来源: https://example.invalid/research\nL3 资料唯一标记"


class RecordingResearchModel(BaseChatModel):
    script: list[AIMessage]
    inputs: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-research"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        response = self.script[len(self.inputs)]
        self.inputs.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.fixture
def recall_rows(redis_cache, monkeypatch, tmp_path):
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(C, "_embed", lambda q: [0.8, 0.6, 0.0] if q == REPHRASED else [1.0, 0.0, 0.0])
    rows = [{"id": "first", "topic": "首条主题", "text": "记忆正文\n- 正文里的清单",
             "metadata": {"sources": ["https://example.invalid/memory"]},
             "cosine": None, "sparse_rank": 1, "rank_score": 0.03}]
    monkeypatch.setattr(M, "hybrid_recall", lambda *args, **kwargs: list(rows))
    return rows


def load(query=QUERY):
    state = MA.AgentState(request=query, user_id=USER, next="research")
    result = MA.load_memory_node(state)
    return result, MA.route_after_compose(state.model_copy(update=result))


@pytest.fixture
def run_researcher(recall_rows, monkeypatch):
    C.semantic_set(QUERY, SEARCH_TEXT, 3600)

    def unexpected_provider(*args, **kwargs):
        pytest.fail("Synthetic research must not reach an external provider")

    monkeypatch.setattr(W, "_provider", unexpected_provider)
    monkeypatch.setattr(W, "FallbackProvider", unexpected_provider)

    def run(*tool_calls):
        result, route = load()
        assert route == "reviewer"
        model = RecordingResearchModel(script=[
            *(AIMessage(content="", tool_calls=calls) for calls in tool_calls),
            AIMessage(content="调研完成"),
        ])
        monkeypatch.setattr(A, "_build_llm", lambda **kwargs: model)
        monkeypatch.setattr(MA, "_build_llm", lambda **kwargs: model)
        monkeypatch.setattr(MA, "_TEAM_WORKERS", MA._build_workers())
        ctx = TeamContext(user_id=USER, profiles=[], memory_slice=result["memory_text"],
                          memory_mode=result["memory_high"])
        answer = asyncio.run(MA._run_expert("researcher", QUERY, ctx=ctx))
        assert answer == "调研完成"
        return model.inputs

    return run


def test_researcher_model_receives_search_reference_once_after_tool_use(run_researcher):
    search = {"name": "search_web", "args": {"query": QUERY}, "id": "search-original"}
    first, followup = run_researcher([search])

    first_prompt = "\n".join(msg.content for msg in first if isinstance(msg, SystemMessage))
    assert "第一次调用 search_web 的 query 必须用用户的原始问题" in first_prompt
    assert 'source="search_cache"' in first_prompt and SEARCH_TEXT in first_prompt
    assert isinstance(followup[-2], AIMessage)
    assert followup[-2].tool_calls[0]["id"] == "search-original"
    tool = followup[-1]
    assert isinstance(tool, ToolMessage)
    assert (tool.name, tool.tool_call_id, tool.status) == ("search_web", "search-original", "success")
    assert 'source="search"' in tool.content and SEARCH_TEXT in tool.content
    assert sum(msg.content.count(SEARCH_TEXT) for msg in followup) == 1
    assert any("记忆正文" in msg.content for msg in followup if isinstance(msg, SystemMessage))


@pytest.mark.parametrize("trim_original", [False, True], ids=["two-searches", "original-trimmed"])
def test_researcher_model_deduplicates_exact_and_semantic_tool_results(
    run_researcher, monkeypatch, trim_original,
):
    assert C.semantic_get_stats(QUERY)[1]["mode"] == "exact_hit"
    assert C.semantic_get_stats(REPHRASED)[1]["mode"] == "semantic_hit"
    exact = {"name": "search_web", "args": {"query": QUERY}, "id": "search-original"}
    rewritten = {"name": "search_web", "args": {"query": REPHRASED}, "id": "search-rewritten"}
    calls = [[exact], [rewritten]]
    if trim_original:
        monkeypatch.setattr(settings, "context_tool_trigger_tokens", 1000)
        fetches = []
        for index in range(2):
            url = f"https://example.invalid/after-search-{index}"
            C.page_set(url, "合成页面正文" * 600, "fetch")
            fetches.append({"name": "fetch_web_page", "args": {"url": url}, "id": f"page-{index}"})
        calls.append(fetches)

    inputs = run_researcher(*calls)
    after_searches = inputs[2]
    searches = [msg for msg in after_searches if isinstance(msg, ToolMessage)]
    assert [(msg.name, msg.tool_call_id, msg.status) for msg in searches] == [
        ("search_web", "search-original", "success"),
        ("search_web", "search-rewritten", "success"),
    ]
    assert [(call["id"], call["args"]["query"])
            for msg in after_searches if isinstance(msg, AIMessage) for call in msg.tool_calls] == [
        ("search-original", QUERY), ("search-rewritten", REPHRASED),
    ]
    assert [sum(msg.content.count(SEARCH_TEXT) for msg in messages) for messages in inputs] == [1] * len(inputs)
    assert SEARCH_TEXT in searches[0].content and 'source="search"' in searches[0].content
    assert "search-original" in searches[1].content

    if trim_original:
        tools = [msg for msg in inputs[-1] if isinstance(msg, ToolMessage)]
        assert [msg.tool_call_id for msg in tools] == ["search-original", "search-rewritten", "page-0", "page-1"]
        assert tools[0].response_metadata["context_editing"]["cleared"]
        assert SEARCH_TEXT in tools[1].content and 'source="search"' in tools[1].content


@pytest.mark.parametrize("search_original_first", [False, True], ids=["cache-reference", "two-results"])
def test_researcher_keeps_distinct_search_results(run_researcher, monkeypatch, search_original_first):
    query = "查证不同主题"
    monkeypatch.setattr(C, "_embed", lambda q: [0.0, 1.0, 0.0] if q == query else [1.0, 0.0, 0.0])

    def search(request):
        assert request == query
        return [SimpleNamespace(title="补充来源", url="https://example.invalid/fresh",
                                content="L3 资料唯一标记\n新搜索补充信息")]

    monkeypatch.setattr(W, "_provider", lambda *args: object())
    monkeypatch.setattr(W, "FallbackProvider", lambda providers: SimpleNamespace(search=search))
    calls = [[{"name": "search_web", "args": {"query": query}, "id": "search-new"}]]
    if search_original_first:
        calls.insert(0, [{"name": "search_web", "args": {"query": QUERY}, "id": "search-original"}])
    followup = run_researcher(*calls)[-1]

    assert sum(msg.content.count(SEARCH_TEXT) for msg in followup) == 1
    tool = followup[-1]
    assert isinstance(tool, ToolMessage) and tool.tool_call_id == "search-new"
    assert "https://example.invalid/fresh" in tool.content and "新搜索补充信息" in tool.content
    assert C.semantic_get(query) in tool.content


def test_researcher_keeps_cached_reference_when_matching_tool_body_is_trimmed(run_researcher, monkeypatch):
    monkeypatch.setattr(settings, "context_tool_trigger_tokens", 1000)
    fetches = []
    for index in range(3):
        url = f"https://example.invalid/page-{index}"
        C.page_set(url, "合成页面正文" * 600, "fetch")
        fetches.append({"name": "fetch_web_page", "args": {"url": url}, "id": f"page-{index}"})
    search = {"name": "search_web", "args": {"query": QUERY}, "id": "search-original"}
    _, after_search, after_fetches = run_researcher([search], fetches)

    assert sum(msg.content.count(SEARCH_TEXT) for msg in after_search) == 1
    tools = [msg for msg in after_fetches if isinstance(msg, ToolMessage)]
    assert [msg.tool_call_id for msg in tools] == ["search-original", "page-0", "page-1", "page-2"]
    assert SEARCH_TEXT not in tools[0].content
    assert any(SEARCH_TEXT in msg.content for msg in after_fetches if isinstance(msg, SystemMessage))


@pytest.mark.parametrize(("score", "expected_route"), [
    (None, "reviewer"),
    (0.91, "memory_postprocess"),
], ids=["lexical-only", "dense-evidence"])
def test_qa_preserves_evidence_confidence_and_reviewer_route(recall_rows, monkeypatch, score, expected_route):
    recall_rows.append({"id": "second", "topic": "次条主题", "text": "次条正文",
                        "cosine": score, "sparse_rank": 2, "rank_score": 0.02})

    cold = load()

    def unexpected_recall(*args, **kwargs):
        pytest.fail("Warm QA lookups should reuse the original evidence without retrieving again")

    monkeypatch.setattr(MA, "search_research", unexpected_recall)
    exact = load()
    semantic = load(REPHRASED)

    assert cold[0]["memory_high"] is (score is not None)
    assert [result[0]["memory_high"] for result in (exact, semantic)] == [cold[0]["memory_high"]] * 2
    assert [result[1] for result in (cold, exact, semantic)] == [expected_route] * 3
    cached = C.qa_get(USER, REPHRASED, deletion_revision=0)
    assert cached["sim"] == pytest.approx(0.8)
    assert cached["memory_score"] == (score or 0.0)


def test_qa_preserves_hit_count_and_selected_memory(recall_rows):
    cold, _ = load()
    recall_rows.clear()
    expected = {"memory_text": "- 记忆正文\n- 正文里的清单",
                "memory_hits": 1, "old_topic": "首条主题", "old_memory": "记忆正文\n- 正文里的清单",
                "memory_high": False}

    assert cold == expected
    for query in (QUERY, REPHRASED):
        result, _ = load(query)
        assert result == expected


def test_qa_injects_live_search_reference_once_per_turn(recall_rows):
    C.semantic_set(QUERY, "合成搜索材料一", 3600)

    for query in (QUERY, QUERY, REPHRASED, QUERY):
        result, _ = load(query)
        assert result["memory_text"].count("合成搜索材料一") == 1
        assert result["memory_text"].count('source="search_cache"') == 1


def test_qa_outlives_search_without_retaining_expired_reference(recall_rows, redis_cache):
    r, _ = redis_cache
    C.semantic_set(QUERY, "已过期搜索材料", 3600)
    assert "已过期搜索材料" in load()[0]["memory_text"]
    qa_key = C._record_key("qa", USER, QUERY, deletion_revision=0)
    search_key = C._record_key("semantic", settings.user_id, QUERY)
    assert r.expires[qa_key] > r.expires[search_key]
    r.expires[search_key] = 0.0
    recall_rows.clear()

    for query in (QUERY, REPHRASED):
        assert load(query)[0]["memory_text"] == "- 记忆正文\n- 正文里的清单"

    C.semantic_set(REPHRASED, "刷新后搜索材料", 3600)
    for query in (REPHRASED, QUERY, REPHRASED):
        text = load(query)[0]["memory_text"]
        assert "已过期搜索材料" not in text
        assert text.count("刷新后搜索材料") == 1


@pytest.mark.parametrize("query", [QUERY, REPHRASED], ids=["exact", "semantic"])
def test_qa_ignores_old_strong_records_with_unverifiable_evidence(recall_rows, redis_cache, query):
    r, _ = redis_cache
    old_scope = f"{C._key_hash(USER)}_strong_0"
    old_key = f"{C._prefix()}qa:{old_scope}:{C._key_hash(QUERY)}"
    r.data[old_key] = {
        "kind": "qa", "scope": old_scope, "has_vector": "1", "emb": C._vector(QUERY),
        "topics": C._key_hash("旧主题"),
        "body": json.dumps({"query": QUERY, "memory_text": "- 旧条目\n旧搜索材料",
                            "old_memory": "旧条目", "old_topic": "旧主题", "topics": ["旧主题"]}),
    }

    assert load(query)[0]["memory_text"] == "- 记忆正文\n- 正文里的清单"
    assert old_key in r.data
