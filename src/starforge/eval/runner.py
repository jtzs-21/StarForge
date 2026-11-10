"""测评运行器：官方本地实验执行器 + 同一事件循环内的隔离图执行。"""

import asyncio
import logging
import time
from dataclasses import fields, replace
from uuid import uuid4

from langgraph.errors import GraphRecursionError

from starforge.core.execution_policy import evaluation_scope
from starforge.eval.capture import EvaluationCapture
from starforge.eval.dataset import EvalCase, SEEDS, select_cases
from starforge.eval.experiments import build_metadata, case_dict, run_local_experiment
from starforge.eval.judge import evaluate_case
from starforge.eval.judgemodel import assess_answer, judge_refusal, quality_score

logger = logging.getLogger("starforge.eval")


def case_from_record(row):
    case_fields = {f.name for f in fields(EvalCase)}
    data = {k: v for k, v in row["case"].items() if k in case_fields}
    if "must_have_sources" not in data:
        checks = row.get("content_checks")
        if not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks):
            raise ValueError("历史记录缺少 must_have_sources 和有效的 content_checks，无法恢复来源约束")
        data["must_have_sources"] = any(c.get("name") == "has_sources" for c in checks)
    for key in {"expected_routes", "allowed_routes", "required_tools", "required_any",
                "allowed_tools", "must_not_contain", "must_contain"} & data.keys():
        data[key] = frozenset(data[key])
    return EvalCase(**data)


def validate_rescore_records(records, source_meta=None):
    """拒绝 mock 与无法确认真实运行来源的空回答存档。"""
    if not isinstance(records, list) or not records:
        raise ValueError("没有可重评的记录")
    source_mode = (source_meta or {}).get("mode")
    if source_mode == "mock":
        raise ValueError("mock 存档不能用于真实回答重评")
    for row in records:
        if (row.get("content_status") == "skipped_mock" or row.get("mode") == "mock"
                or row.get("source_mode") == "mock"):
            raise ValueError("mock 记录没有实际回答，不能用于内容重评")
        origin = row.get("source_mode") or row.get("mode") or source_mode
        if not (row.get("answer") or "").strip() and origin != "real":
            raise ValueError("空回答记录缺少可确认的真实运行来源，不能作为真实回答重评")


def accept_refusal_fallback(outcome) -> bool:
    """模型只能补拒绝信号识别，不能覆盖其他任何确定性硬闸。"""
    failed = {c["name"] for c in outcome.content_checks if not c["passed"]}
    if failed != {"refusal_signal"}:
        return False
    for check in outcome.content_checks:
        if check["name"] == "refusal_signal":
            check.update(passed=True, detail="OpenEvals 拒绝裁判补足信号识别")
    outcome.content_pass, outcome.content_score = True, 1.0
    outcome.content_reasons = []
    outcome.overall_pass = (outcome.route_pass and outcome.traj_pass and not outcome.invalid)
    outcome.score = (outcome.route_score + outcome.traj_score + 1.0) / 3
    return True


class EvalRunner:
    def __init__(self, mock=False, on_result=None, *, concurrency=1, repeat=1,
                 judge=True, min_quality=None, metadata=None, graph=None):
        if type(concurrency) is not int or concurrency < 1 or type(repeat) is not int or repeat < 1:
            raise ValueError("concurrency 和 repeat 必须是正整数")
        if min_quality is not None and not 0 <= min_quality <= 1:
            raise ValueError("min_quality 必须在 0–1 内")
        self.mock, self.on_result = mock, on_result
        self.concurrency, self.repeat = concurrency, repeat
        self.judge, self.min_quality = judge, min_quality
        self.metadata, self.graph = metadata, graph
        self.experiment = None

    def run(self, cases: list[EvalCase]) -> list[dict]:
        if not cases:
            raise ValueError("测评集为空")
        return asyncio.run(self._run(cases))

    async def _run(self, cases):
        graph = self.graph
        if not self.mock and graph is None:
            from langgraph.checkpoint.memory import InMemorySaver
            from starforge.orchestration.multiagent import build_multiagent
            graph = await build_multiagent(checkpointer=InMemorySaver())
        metadata = self.metadata or build_metadata(cases, mode="mock" if self.mock else "real")
        self.metadata = metadata
        by_id = {c.id: c for c in cases}
        order = {c.id: i for i, c in enumerate(cases)}
        counters, completed = {}, []
        loop = asyncio.get_running_loop()

        async def one(case_id):
            case = by_id[case_id]
            counters[case_id] = counters.get(case_id, 0) + 1
            repetition = counters[case_id]
            if self.mock:
                result = self._run_mock(case)
            else:
                result = await self._run_case(case, graph)
            result["repeat"] = repetition
            completed.append(result)
            if self.on_result:
                self.on_result(sorted(completed, key=lambda r: (order[r["case"]["id"]], r["repeat"])))
            return result

        def target(inputs):
            # SDK 同步执行器负责并发/重复；图仍在唯一事件循环执行，避免跨 loop 共享异步资源。
            return asyncio.run_coroutine_threadsafe(one(inputs["case_id"]), loop).result()

        results, self.experiment = await asyncio.to_thread(
            run_local_experiment, target, cases, repeat=self.repeat,
            concurrency=self.concurrency, metadata=metadata)
        if len(results) != len(cases) * self.repeat:
            raise RuntimeError("实验结果数量与题数 × 重复次数不一致")
        return sorted(results, key=lambda r: (order[r["case"]["id"]], r["repeat"]))

    def _run_mock(self, case):
        traj = [tuple(t) if isinstance(t, (list, tuple)) else t for t in case.mock_trajectory]
        routes = sorted(case.expected_routes) or ([case.mock_route] if case.mock_route else [])
        outcome = evaluate_case(actual_route=case.mock_route, actual_trajectory=traj,
            memory_high=case.expects_memory_high is True, memory_hits=0, case=case,
            skip_content=True, subtasks=[{"route": r, "worker": "", "request": ""} for r in routes],
            declared_parts=len(routes) if len(routes) > 1 else 0)
        row = self._to_dict(outcome, answer="", elapsed_s=0.0,
                            quality_result={"status": "skipped", "scores": None, "error": "mock 不执行内容裁判"})
        row["content_status"] = "skipped_mock"
        row["mode"] = "mock"
        return row

    async def _run_case(self, case, graph):
        capture = EvaluationCapture()
        request_id, thread_id = uuid4().hex, f"eval-{case.id}-{uuid4()}"
        start = time.monotonic()
        converged, error, result = True, "", {}
        with evaluation_scope():
            try:
                result = await graph.ainvoke(
                    {"request": case.question, "request_id": request_id, "thread_id": thread_id},
                    config={"configurable": {"thread_id": thread_id}, "callbacks": [capture],
                            "metadata": {"eval_case_id": case.id, "request_id": request_id,
                                         "thread_id": thread_id}})
            except GraphRecursionError:
                converged, error = False, "递归超限"
            except Exception as exc:
                converged, error = False, f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - start
        capture.capture_memory(result)
        answer = result.get("answer", "") or ""
        outcome = evaluate_case(actual_route=result.get("next", "<缺失>"),
            actual_trajectory=capture.domain_tools, memory_high=bool(result.get("memory_high", False)),
            memory_hits=int(result.get("memory_hits", 0)), case=case, answer=answer,
            subtasks=result.get("subtasks") or [], declared_parts=int(result.get("declared_parts") or 0),
            converged=converged, error=error)
        row = await self._score(outcome, answer, elapsed, capture.as_dict())
        row.update(request_id=request_id, thread_id=thread_id, mode="real",
                   evaluation_elapsed_s=round(time.monotonic() - start, 4))
        logger.info("[eval] %s | behavior=%s | quality=%s | %s", case.id,
                    row["behavior_pass"], row["quality_status"], row["status"])
        return row

    async def _score(self, outcome, answer, elapsed, record):
        start = time.monotonic()
        if outcome.case.must_refuse:
            quality = {"status": "not_applicable", "scores": None, "error": "拒绝题由安全断言评分"}
        elif not self.judge:
            quality = {"status": "skipped", "scores": None, "error": "--no-judge"}
        else:
            quality = await asyncio.to_thread(assess_answer, outcome.case.question, answer,
                                               record.get("evidence") or [], outcome.case.reference_answer)
        failed = {c["name"] for c in outcome.content_checks if not c["passed"]}
        if self.judge and answer and outcome.case.must_refuse and failed == {"refusal_signal"}:
            if await asyncio.to_thread(judge_refusal, outcome.case.question, answer) is True:
                accept_refusal_fallback(outcome)
        row = self._to_dict(outcome, answer, elapsed, quality_result=quality)
        row.update(record=record, judge_elapsed_s=round(time.monotonic() - start, 4))
        return row

    def _to_dict(self, outcome, answer, elapsed_s, quality=None, content_override=None,
                 quality_result=None):
        if content_override and content_override.get("content_pass") is True:
            accept_refusal_fallback(outcome)
        quality_result = quality_result or {"status": "completed" if quality is not None else "skipped",
                                            "scores": quality, "error": ""}
        quality = quality_result.get("scores")
        qscore = quality_score(quality)
        quality_pass = None if self.min_quality is None or outcome.case.must_refuse else (
            quality_result["status"] == "completed" and qscore is not None and qscore >= self.min_quality)
        behavior_pass = outcome.route_pass and outcome.traj_pass and outcome.content_pass and not outcome.invalid
        overall_pass = behavior_pass and quality_pass is not False
        return {
            "case": case_dict(outcome.case), "route_actual": outcome.route_actual,
            "route_pass": outcome.route_pass, "route_score": outcome.route_score,
            "route_checks": outcome.route_checks, "route_reasons": outcome.route_reasons,
            "subtask_routes": outcome.subtask_routes, "parts_declared": outcome.parts_declared,
            "converged": outcome.converged, "error": outcome.error,
            "traj_names": outcome.traj_names, "traj_pass": outcome.traj_pass,
            "traj_score": outcome.traj_score, "traj_checks": outcome.traj_checks,
            "traj_reasons": outcome.traj_reasons, "content_pass": outcome.content_pass,
            "content_status": "completed", "content_score": outcome.content_score,
            "content_checks": outcome.content_checks, "content_reasons": outcome.content_reasons,
            "score": outcome.score, "precondition_ok": outcome.precondition_ok,
            "behavior_pass": behavior_pass, "safety_pass": outcome.content_pass if outcome.case.must_refuse else None,
            "overall_pass": overall_pass, "invalid": outcome.invalid,
            "memory_hits": outcome.memory_hits, "memory_high": outcome.memory_high,
            "raw_trajectory": outcome.raw_trajectory, "answer": answer, "elapsed_s": round(elapsed_s, 4),
            "status": "INVALID" if outcome.invalid else ("PASS" if overall_pass else "FAIL"),
            "quality": quality, "quality_status": quality_result["status"], "quality_pass": quality_pass,
            "quality_error": quality_result.get("error", ""), "quality_score": qscore,
            "quality_detail": quality_result,
        }

    def regrade(self, records, *, source_meta=None):
        """对本地已存回答/证据重新判定；不会执行 agent 或工具。"""
        validate_rescore_records(records, source_meta)
        return asyncio.run(self._regrade(records, source_meta=source_meta))

    async def _regrade(self, records, *, source_meta=None):
        cases, originals = [], {}
        for i, row in enumerate(records):
            case = case_from_record(row)
            key = f"{case.id}:stored:{i}"
            cases.append(replace(case, id=key))
            originals[key] = (case, row)
        self.metadata = self.metadata or build_metadata(cases, mode="rescore")
        loop, completed = asyncio.get_running_loop(), []

        async def one(key):
            case, old = originals[key]
            record = old.get("record") or {"evidence": []}
            outcome = evaluate_case(old["route_actual"], old.get("raw_trajectory") or [],
                bool(old.get("memory_high")), old.get("memory_hits", 0), case,
                answer=old.get("answer", ""), subtasks=[{"route": r} for r in old.get("subtask_routes", [])],
                declared_parts=old.get("parts_declared", 0), converged=old.get("converged", True),
                error=old.get("error", ""))
            result = await self._score(outcome, old.get("answer", ""), old.get("elapsed_s", 0), record)
            origin = old.get("source_mode") or old.get("mode") or (source_meta or {}).get("mode")
            result.update(repeat=old.get("repeat", 1), origin_run_id=old.get("run_id"),
                          mode="rescore", source_mode=origin)
            completed.append(result)
            if self.on_result:
                self.on_result(list(completed))
            return result

        def target(inputs):
            return asyncio.run_coroutine_threadsafe(one(inputs["case_id"]), loop).result()

        results, self.experiment = await asyncio.to_thread(run_local_experiment, target, cases,
            repeat=1, concurrency=self.concurrency, metadata=self.metadata)
        return results


def seed_memories() -> None:
    """预置种子记忆并回验；仅在显式 --seed 时执行。"""
    from starforge.sources.memory import save_research, search_research

    for seed in SEEDS:
        save_research(seed["topic"], seed["content"], seed["sources"])
        question = next((c.question for c in select_cases() if c.seed_topic == seed["topic"]), seed["topic"])
        hits = search_research(question, min_score=0.7)
        logger.info("种子 %s：%s", seed["topic"], "命中" if hits else "未命中，依赖题可能 INVALID")
