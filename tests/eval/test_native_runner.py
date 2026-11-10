"""真实 LangGraph + LangSmith 本地执行，无外部服务。"""

import asyncio
import json
import socket
from typing import TypedDict

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from starforge.core.execution_policy import evaluation_scope, is_evaluating
from starforge.eval.dataset import EvalCase
from starforge.eval.experiments import build_metadata
from starforge.eval import runner as R
from starforge.eval.run import main, parse_args


class ToolModel(BaseChatModel):
    @property
    def _llm_type(self): return "offline-tools"

    def bind_tools(self, tools, **kwargs): return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        question = next(m.content for m in messages if isinstance(m, HumanMessage))
        if any(isinstance(m, ToolMessage) for m in messages):
            message = AIMessage(content="answer:" + question)
        else:
            message = AIMessage(content="", tool_calls=[{"id": "lookup-1", "name": "lookup",
                                                        "args": {"question": question}}])
        message.usage_metadata = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
        return ChatResult(generations=[ChatGeneration(message=message)])


class State(TypedDict, total=False):
    request: str
    request_id: str
    thread_id: str
    memory_text: str
    next: str
    answer: str
    subtasks: list


def make_graph():
    active, peak = 0, [0]

    @tool
    async def lookup(question: str) -> str:
        """Retrieve deterministic test evidence."""
        nonlocal active
        assert is_evaluating()
        active += 1
        peak[0] = max(peak[0], active)
        try:
            await asyncio.sleep(0.02)
            return "evidence:" + question
        finally:
            active -= 1

    agent = create_agent(ToolModel(), tools=[lookup])

    def safety_gate(state):
        return {"memory_text": "memory:" + state["request"]}

    async def team(state):
        out = await agent.ainvoke({"messages": [HumanMessage(content=state["request"])]})
        return {"next": "research", "answer": out["messages"][-1].content,
                "subtasks": [{"route": "research"}]}

    builder = StateGraph(State)
    builder.add_node("safety_gate", safety_gate)
    builder.add_node("team", team)
    builder.add_edge(START, "safety_gate")
    builder.add_edge("safety_gate", "team")
    builder.add_edge("team", END)
    return builder.compile(checkpointer=InMemorySaver()), peak


def test_native_experiment_concurrency_repetition_evidence_and_no_network(monkeypatch, caplog):
    graph, peak = make_graph()
    cases = [EvalCase(id=q, question=q, expected_route="research",
                     required_tools=frozenset({"lookup"}), allowed_tools=frozenset({"lookup"}))
             for q in ("alpha", "beta")]

    def judge(question, answer, evidence, reference):
        assert evidence
        assert all(question in e["content"] for e in evidence)
        assert any(e["kind"] == "tool" for e in evidence)
        assert any(e["kind"] == "memory" for e in evidence)
        return {"status": "completed", "scores": {
            k: {"score": 9, "reason": "supported"} for k in ("faithfulness", "relevancy", "groundedness")}}

    monkeypatch.setattr(R, "assess_answer", judge)
    attempts = []

    def forbidden(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("本地评测不能联网")

    progress = []
    runner = R.EvalRunner(graph=graph, repeat=2, concurrency=2,
                         on_result=lambda rows: progress.append(len(rows)))
    async def run():
        # Windows 的事件循环初始化会建立本地 socketpair；先创建 loop 再封锁业务网络。
        monkeypatch.setattr(socket.socket, "connect", forbidden)
        return await runner._run(cases)

    results = asyncio.run(run())
    assert len(results) == 4
    assert progress == [1, 2, 3, 4]
    assert peak[0] == 2
    assert not attempts
    assert [(r["case"]["id"], r["repeat"]) for r in results] == [
        ("alpha", 1), ("alpha", 2), ("beta", 1), ("beta", 2)]
    for row in results:
        assert row["status"] == "PASS", row
        assert row["quality_status"] == "completed", row
        assert len(row["record"]["tools"]) == 1
        assert row["record"]["tools"][0]["args"] == {"question": row["case"]["question"]}
        assert row["record"]["usage"]["input_tokens"] == 10
        assert row["record"]["models"][0]["messages"][0][0]["content"] == row["case"]["question"]
        assert row["run_id"] and row["example_id"] and row["feedback"]
    assert runner.experiment["upload_results"] is False
    assert {f["key"]: f["score"] for f in runner.experiment["summary"]}["quality_coverage"] == 1
    assert not any(r.levelno >= 40 and r.name.startswith("langsmith") for r in caplog.records)
    assert not is_evaluating()


def test_request_policy_does_not_change_other_tasks_or_global_switches(monkeypatch):
    from starforge.core import cache
    from starforge.orchestration import multiagent as M

    monkeypatch.setattr(cache, "_SEMANTIC_CACHE", True)
    monkeypatch.setattr(M, "_MEMORY_PERSIST", True)
    monkeypatch.setattr(M.threading, "Thread", lambda *a, **kw: pytest.fail("评测不应启动记忆后台线程"))

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def evaluating():
            with evaluation_scope():
                assert not cache.semantic_cache_enabled()
                assert M.memory_creator_node(M.AgentState(request="x")) == {}
                assert M.memory_updater_node(M.AgentState(request="x")) == {}
                entered.set()
                await release.wait()
                raise ValueError("cancelled scenario")

        task = asyncio.create_task(evaluating())
        await entered.wait()
        assert cache.semantic_cache_enabled() and not is_evaluating()
        release.set()
        with pytest.raises(ValueError):
            await task
        assert cache._SEMANTIC_CACHE is True and M._MEMORY_PERSIST is True
        assert not is_evaluating()
    asyncio.run(run())


def test_tool_failures_are_recorded_and_never_used_as_fact_evidence():
    from uuid import uuid4
    from starforge.eval.capture import EvaluationCapture

    capture, run_id = EvaluationCapture(), uuid4()
    capture.on_tool_start({"name": "lookup"}, "{}", run_id=run_id, inputs={})
    capture.on_tool_error(RuntimeError("failed"), run_id=run_id)
    assert capture.tools[0]["status"] == "failed"
    assert capture.evidence == []


def test_project_tool_failure_sentinel_is_not_factual_evidence():
    from uuid import uuid4
    from starforge.eval.capture import EvaluationCapture
    from starforge.tools.contract import tool_failure

    capture, run_id = EvaluationCapture(), uuid4()
    capture.on_tool_start({"name": "nasa_apod"}, "{}", run_id=run_id, inputs={})
    capture.on_tool_end(ToolMessage(content=tool_failure("NASA", "unavailable"), tool_call_id="x"), run_id=run_id)
    assert capture.tools[0]["status"] == "failed"
    assert capture.evidence == []


def test_rescore_uses_saved_evidence_without_agent_execution(monkeypatch):
    c = EvalCase(id="saved", question="q", expected_route="chat")
    outcome = R.evaluate_case("chat", [], False, 0, c, answer="saved answer")
    saved = R.EvalRunner()._to_dict(outcome, "saved answer", 2)
    saved.update(repeat=1, run_id="old-id", record={"evidence": [{"content": "saved evidence"}]})
    seen = []

    def judge(question, answer, evidence, reference):
        seen.append((answer, evidence))
        return {"status": "completed", "scores": {
            k: {"score": 8, "reason": "ok"} for k in ("faithfulness", "relevancy", "groundedness")}}

    monkeypatch.setattr(R, "assess_answer", judge)
    result = R.EvalRunner().regrade([saved])[0]
    assert seen == [("saved answer", [{"content": "saved evidence"}])]
    assert result["origin_run_id"] == "old-id" and result["run_id"] != "old-id"


def test_cli_mock_persists_native_experiment_and_version_metadata(tmp_path):
    out = tmp_path / "eval"
    assert main(["--mock", "--ids", "v2-data-02", "--repeat", "2", "--concurrency", "2", "--out", str(out)]) == 0
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    rows = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    assert meta["dataset_hash"] and meta["source_hash"] and meta["criteria_version"]
    assert meta["dependencies"]["agentevals"] != "not-installed"
    assert meta["upload_results"] is False
    assert len(rows) == 2 and len((out / "cases.partial.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert (out / "experiment.json").exists()
    compared = tmp_path / "compared"
    assert main(["--mock", "--ids", "v2-data-02", "--repeat", "2", "--concurrency", "2",
                 "--compare", str(out), "--out", str(compared)]) == 0
    comparison = json.loads((compared / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["pairs"] == 2 and comparison["pass_rate_delta"] == 0


@pytest.mark.parametrize("args", [["--repeat", "0"], ["--concurrency", "0"],
    ["--min-quality", "nan"], ["--no-judge", "--min-quality", "0.7"],
    ["--mock", "--clean-redis"], ["--rescore", "x", "--repeat", "2"]])
def test_cli_rejects_invalid_execution_or_quality_options(args):
    with pytest.raises(SystemExit) as exc:
        parse_args(args)
    assert exc.value.code == 2


def test_cli_returns_nonzero_on_failed_behavior(tmp_path, monkeypatch):
    c = EvalCase(id="broken", question="q", expected_route="chat", mock_route="research")
    import starforge.eval.run as cli
    monkeypatch.setattr(cli, "CASES", (c,))
    assert main(["--mock", "--out", str(tmp_path / "failed")]) == 1


def test_cli_refuses_existing_output_without_corrupting_it(tmp_path):
    path = tmp_path / "run_meta.json"
    path.write_text('{"original": true}', encoding="utf-8")
    assert main(["--mock", "--out", str(tmp_path)]) == 2
    assert json.loads(path.read_text(encoding="utf-8")) == {"original": True}
