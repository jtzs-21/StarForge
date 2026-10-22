"""剩余链路问题的隔离回归。"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading

import httpx
import pytest
from langchain_core.messages import AIMessageChunk
from pydantic import ValidationError

from starforge.config import settings
from starforge.core.executor import BoundedExecutor, BusyExecutor
from starforge.core.redact import redact
from starforge.middleware import logger as logs
from starforge.orchestration import multiagent as MA
from starforge.routers import ask as ASK
from starforge.schemas.ask import AskRequest, ThreadsExistRequest
from starforge.sources import memory as M
from starforge.tools import fetch as F, web_tools as W


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(M, "invalidate_qa_for_topic", lambda _: None)


def test_running_sync_call_keeps_capacity_after_async_timeout():
    pool = BoundedExecutor(1, name="capacity-test")
    entered, release = threading.Event(), threading.Event()
    def blocking():
        entered.set()
        release.wait(2)
    try:
        future = pool.submit(blocking)
        assert entered.wait(1)
        async def run():
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.wrap_future(future), timeout=0.01)
        asyncio.run(run())
        with pytest.raises(BusyExecutor):
            pool.submit(lambda: None)
        release.set()
        future.result(timeout=1)
    finally:
        release.set()
        pool.shutdown(wait=True, cancel_futures=True)


def test_query_lock_is_never_replaced_while_a_caller_holds_reference():
    first = W._query_lock("stable-query")
    for index in range(W._MAX_QUERY_LOCKS * 4):
        W._query_lock(f"other-{index}")
    assert W._query_lock("stable-query") is first
    assert len(W._query_locks) <= W._MAX_QUERY_LOCKS


def test_dns_capacity_failure_is_bounded_and_reported(monkeypatch):
    class Pool:
        def submit(self, *args, **kwargs):
            raise BusyExecutor
    monkeypatch.setattr(F, "_dns_pool", Pool())
    with pytest.raises(httpx.ConnectTimeout, match="容量已满"):
        F.public_target("https://example.com")


def test_dns_busy_does_not_disable_host_or_trigger_paid_fallback(monkeypatch):
    def busy(_):
        raise F.DNSBusy("busy")
    monkeypatch.setattr(W, "fetch_text", busy)
    monkeypatch.setattr(W, "fetch_via_cloud", lambda _: pytest.fail("容量不足不应走云兜底"))
    monkeypatch.setattr(W, "_local_dead_hosts", {})
    assert "工具失败" in W.fetch_web_page.invoke({"url": "https://example.com"})
    assert W._local_dead_hosts == {}


def test_rejected_request_does_not_wait_for_memory_and_router(monkeypatch):
    release = threading.Event()
    def slow_memory(_):
        release.wait(2)
        return {}
    async def unsafe(_):
        return {"safety_verdict": "unsafe", "next": "refuse"}
    async def slow_route(_):
        await asyncio.sleep(10)
        return {}
    monkeypatch.setattr(MA, "load_memory_node", slow_memory)
    monkeypatch.setattr(MA, "_gate_verdict", unsafe)
    monkeypatch.setattr(MA, "_jev_probe", slow_route)
    async def run():
        try:
            result = await asyncio.wait_for(MA.safety_gate_node(MA.AgentState()), 0.5)
            assert result["next"] == "refuse"
        finally:
            release.set()
    asyncio.run(run())


def test_router_budget_falls_back_and_keeps_current_request_last(monkeypatch):
    seen = []
    async def classify(request, criteria):
        seen.append(request)
        await asyncio.sleep(10)
    monkeypatch.setattr(MA.jev_router, "classify", classify)
    monkeypatch.setattr(settings, "route_lookup_seconds", 0.01)
    result = asyncio.run(MA._jev_probe(MA.AgentState(request="现在看木星", conversation=["用户：旧问题"])))
    assert result == {}
    assert seen[0].endswith("本轮用户请求：现在看木星")


def test_history_and_schema_budgets(monkeypatch):
    monkeypatch.setattr(settings, "history_max_chars", 50)
    text = MA._history_text({"conversation": ["x" * 1000, "保留最近内容"]})
    assert "保留最近内容" in text and len(text) < 150
    with pytest.raises(ValidationError):
        AskRequest(request=" \n ")
    with pytest.raises(ValidationError):
        AskRequest(request="q", history=[{"role": "user", "content": "x" * 50000}] * 5)
    with pytest.raises(ValidationError):
        ThreadsExistRequest(thread_ids=["x" * 129])


def test_pending_requests_have_admission_limit(monkeypatch):
    monkeypatch.setattr(settings, "max_pending_asks", 1)
    monkeypatch.setattr(ASK, "_thread_locks", {})
    async def run():
        async with ASK._session_guard("first"):
            with pytest.raises(Exception) as error:
                async with ASK._session_guard("second"):
                    pytest.fail("不应进入超额请求")
            assert error.value.status_code == 429
        assert ASK._thread_locks == {}
    asyncio.run(run())


def test_tool_exception_emits_failure_without_credentials(monkeypatch):
    events = []
    monkeypatch.setattr(logs, "emit_progress", events.append)
    request = SimpleNamespace(tool_call={"name": "fetch_web_page", "id": "call-1", "args": {}})
    logs.tool_monitor._failed(request, RuntimeError("https://example.com/?api_key=private-key"))
    assert events[0]["progress"] == "tool_result"
    assert events[0]["ok"] is False
    assert events[0]["tool_call_id"] == "call-1"
    assert "private-key" not in events[0]["content"]


def test_redaction_covers_config_headers_url_and_log_controls(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "configured-secret")
    text = redact("configured-secret https://u:pass@example.com/?token=secret Bearer abc.def\nforged", single_line=True)
    assert all(value not in text for value in ("configured-secret", "u:pass", "=secret", "abc.def", "\n"))


def test_usage_is_counted_once_per_message_id():
    usage = {"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}
    class Graph:
        async def astream(self, *args, **kwargs):
            for message in (AIMessageChunk(id="one", content="正文"),
                            AIMessageChunk(id="one", content="", usage_metadata=usage),
                            AIMessageChunk(id="one", content="", usage_metadata=usage),
                            AIMessageChunk(id="two", content="", usage_metadata=usage)):
                yield ("team:1", "tools:worker"), "messages", (message, {"lc_agent_name": "researcher"})
        async def aget_state(self, _):
            return SimpleNamespace(values={"answer": "正文"})
    async def run():
        return [frame async for frame in MA.stream_answer("问题", graph=Graph())]
    frames = asyncio.run(run())
    assert len([frame for frame in frames if "usage" in frame]) == 2


def test_memory_cache_revision_advances_without_invalidating_queued_writes(monkeypatch):
    class Mem:
        def add(self, *args, **kwargs):
            return {"results": [{"event": "ADD"}]}
    monkeypatch.setattr(M, "_get_memory", lambda: Mem())
    deletion = M.memory_generation()
    before = M.memory_cache_generation()
    assert M.save_research("木星", "木星是太阳系最大的行星。", expected_generation=deletion) == 1
    assert M.memory_cache_generation() == before + 1
    assert M.memory_generation() == deletion
    assert M.save_research("土星", "土星有环。", expected_generation=deletion) == 1


def test_version_increment_is_atomic_and_sources_are_merged():
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: M._advance_generation(), range(12)))
    assert M.memory_generation() == 12
    M.save_topic_sources("木星", ["https://a.example"])
    M.save_topic_sources("木星", ["https://b.example", "https://a.example"])
    assert M.load_topic_sources("木星")[0] == ["https://a.example", "https://b.example"]


def test_profile_failure_does_not_abort_expert_prompt(monkeypatch):
    def broken(_):
        raise RuntimeError("SQLite unavailable")
    monkeypatch.setattr(MA, "load_profiles", broken)
    assert MA._prefix_researcher(MA.AgentState(request="木星"), memory=False)[-1].content == "木星"


def test_dependent_task_waits_for_data_while_independent_task_runs(monkeypatch):
    calls = []
    async def run():
        parent_started = asyncio.Event()
        independent_ran = asyncio.Event()
        async def worker(state, part, config):
            calls.append(part["task"])
            if part["worker"] == "data_researcher":
                parent_started.set()
                await independent_ran.wait()
                return "真实观测数据"
            if part["worker"] == "observer":
                await parent_started.wait()
                independent_ran.set()
                return "独立观测"
            assert "真实观测数据" in part["task"]
            return "基于数据的讲解"
        monkeypatch.setattr(MA, "_run_worker", worker)
        plan = [{"worker": "data_researcher", "task": "查数据"},
                {"worker": "science_teacher", "task": "解释数据", "depends_on": [0]},
                {"worker": "observer", "task": "独立观测"}]
        result = await asyncio.wait_for(MA._run_plan(MA.AgentState(), plan, {}), 1)
        assert result["subtask_answers"] == ["真实观测数据", "基于数据的讲解", "独立观测"]
    asyncio.run(run())


@pytest.mark.parametrize("failure", ["exception", "empty"])
def test_failed_dependency_is_not_presented_as_available_evidence(monkeypatch, failure):
    called = []
    async def worker(state, part, config):
        called.append(part["worker"])
        if part["worker"] == "data_researcher":
            if failure == "empty":
                return ""
            raise RuntimeError("upstream unavailable")
        return "独立结果"
    monkeypatch.setattr(MA, "_run_worker", worker)
    plan = [{"worker": "data_researcher", "task": "数据"},
            {"worker": "science_teacher", "task": "依赖讲解", "depends_on": [0]},
            {"worker": "observer", "task": "独立"}]
    result = asyncio.run(MA._run_plan(MA.AgentState(), plan, {}))
    assert result["subtask_answers"] == [MA._PART_FAILED, MA._PART_FAILED, "独立结果"]
    assert "science_teacher" not in called


@pytest.mark.parametrize("dependencies", [[1], [-1], [True], "0"])
def test_declare_rejects_forward_or_invalid_dependencies(dependencies):
    result = MA.declare_parts.func(parts=[
        {"worker": "researcher", "task": "第一部分", "depends_on": dependencies},
        {"worker": "observer", "task": "第二部分"},
    ], tool_call_id="plan")
    assert isinstance(result, str) and "depends_on" in result


def test_planning_failures_have_a_finite_honest_exit():
    from langchain_core.messages import ToolMessage
    messages = [ToolMessage(content="无效", name="declare_parts", tool_call_id=str(i)) for i in range(2)]
    result = MA._PlanStop._decision({"messages": messages})
    assert result["jump_to"] == "end"
    assert "未能可靠安排" in result["messages"][0].content


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 2, "invalid"])
def test_router_non_finite_confidence_never_short_circuits_safety(value):
    state = {"safety_verdict": "safe", "request": "木星", "route_hint": {
        "worker": "researcher", "confidence": value, "compound_p": 0,
    }}
    assert MA.jev_fast_reply(state, []) is None


def test_runtime_cleanup_cancels_prune_and_closes_existing_resources(monkeypatch):
    from starforge.orchestration import agents
    from starforge.core import cache
    events = []
    class Saver:
        async def __aexit__(self, *args):
            events.append("checkpoint")
    async def models():
        events.append("models")
    monkeypatch.setattr(MA, "_async_checkpointer", Saver())
    monkeypatch.setattr(MA, "_runtime_closed", False)
    monkeypatch.setattr(agents, "close_model_clients", models)
    monkeypatch.setattr(cache, "close_clients", lambda: events.append("cache"))
    async def run():
        task = asyncio.create_task(asyncio.sleep(10))
        monkeypatch.setattr(MA, "_prune_tasks", {task})
        await MA.close_runtime()
        assert task.cancelled()
        assert MA._async_checkpointer is None
        assert MA._runtime_closed is True
    asyncio.run(run())
    assert events == ["checkpoint", "models", "cache"]


def test_redis_read_failure_triggers_cooldown(monkeypatch):
    from starforge.core import cache
    class Redis:
        closed = False
        def get(self, _):
            raise RuntimeError("redis offline")
        def close(self):
            self.closed = True
    redis = Redis()
    monkeypatch.setattr(cache, "_r", redis)
    monkeypatch.setattr(cache, "_retry_after", 0.0)
    assert cache.cache_get("test") is None
    assert redis.closed
    assert cache._r is None and cache._retry_after > 0
    assert cache._get_redis() is None


def test_expert_tool_budget_leaves_only_final_answer(monkeypatch):
    from langchain_core.messages import ToolMessage
    from starforge.orchestration.agents import _FinalAnswerBudget
    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.tools import tool
    @tool
    def dummy() -> str:
        """返回测试资料。"""
        return "资料"
    monkeypatch.setattr(settings, "max_tools_per_expert", 2)
    request = ModelRequest(model=None, tools=[dummy], messages=[
        ToolMessage(content="资料", tool_call_id=str(i)) for i in range(2)
    ])
    budget = _FinalAnswerBudget()
    assert budget._request(request).tools == []
    assert budget._request(request.override(messages=request.messages[:1])).tools == [dummy]


def test_log_filter_also_sanitizes_exception_traceback(monkeypatch):
    import logging
    import sys
    monkeypatch.setattr(settings, "api_token", "private-log-token")
    try:
        raise RuntimeError("request token=private-log-token")
    except RuntimeError:
        record = logging.LogRecord("starforge", logging.ERROR, __file__, 1,
                                   "failure %s", ("private-log-token",), sys.exc_info())
    assert logs._RedactingFilter().filter(record)
    assert "private-log-token" not in record.getMessage()
    assert "private-log-token" not in record.exc_text


def test_catalog_initialization_is_single_and_zero_magnitude_is_not_missing(monkeypatch):
    from starforge.sources import sky_catalog as catalogue
    created = []
    class Catalogue:
        def __init__(self):
            created.append(self)
    monkeypatch.setattr(catalogue, "_catalog", None)
    monkeypatch.setattr(catalogue, "SkyCatalog", Catalogue)
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(lambda _: catalogue.get_catalog(), range(8)))
    assert len(created) == 1
    assert all(value is created[0] for value in values)
    entries = [{"kind": "star", "iau": "zero", "vmag": 0},
               {"kind": "star", "iau": "fainter", "vmag": 2}]
    assert catalogue._dedupe(entries)[0]["iau"] == "zero"


def test_prefix_search_does_not_scan_unrelated_aliases():
    from starforge.sources import sky_catalog as catalogue
    class Keys:
        reads = 0
        values = [f"{index:05d}" for index in range(10000)]
        def __len__(self):
            return len(self.values)
        def __getitem__(self, index):
            self.reads += 1
            return self.values[index]
    catalog = catalogue.SkyCatalog.__new__(catalogue.SkyCatalog)
    catalog.keys = Keys()
    catalog._index = {"09999": [{"kind": "star", "iau": "target", "vmag": 0}]}
    assert catalog.prefix("09999")[0]["iau"] == "target"
    assert catalog.keys.reads < 40


def test_negative_resolver_cache_has_a_fixed_bound(monkeypatch):
    from starforge.sources import sky_resolver as resolver, sky_online
    monkeypatch.setattr(resolver, "_misses", {})
    monkeypatch.setattr(resolver, "_MAX_MISSES", 3)
    monkeypatch.setattr(sky_online, "lookup", lambda _: None)
    for index in range(20):
        assert resolver._from_online(str(index), str(index)) is None
    assert len(resolver._misses) == 3
    assert resolver._recently_missed("19")


def test_tool_failure_notice_survives_the_answer_body():
    class Graph:
        async def astream(self, *args, **kwargs):
            yield ("team:1",), "custom", {"progress": "tool_result", "name": "search_web",
                                          "ok": False, "content": "internal detail"}
            yield (), "messages", (AIMessageChunk(content="正文"), {"langgraph_node": "compose"})
        async def aget_state(self, _):
            return SimpleNamespace(values={"answer": "正文"})
    async def run():
        return [frame async for frame in MA.stream_answer("问题", graph=Graph())]
    frames = asyncio.run(run())
    notice = next(frame["notice"] for frame in frames if "notice" in frame)
    assert "部分查询未成功" in notice and "联网搜索" in notice
    assert "internal detail" not in notice
    assert frames[-1]["done"] is True and frames[-1]["answer"] == "正文"


def test_chat_does_not_claim_memory_proves_a_previous_question(monkeypatch):
    monkeypatch.setattr(MA, "load_profiles", lambda _: [])
    messages = MA._prefix_chat(MA.AgentState(request="我问过木星吗", memory_text="木星是气态行星"), False)
    assert messages[-1].type == "human" and messages[-1].content == "我问过木星吗"
    assert "不能证明用户问过" in messages[0].content
