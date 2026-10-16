"""测评运行器：mock / real 双模式

- mock=True：不调 LLM、不触网、不碰 Milvus/Redis，用 case.mock_route + mock_trajectory
  直接走 judge 判定逻辑。秒级出结果，用于快速验证"数据集/Judge 对不对"（框架正确性）。
- mock=False：真实调用 agent（build_multiagent + set_trajectory_recorder），跑 LLM + 搜索，
  用真实轨迹判定。验证"模型行为对不对"。

输出统一是"结果 dict 列表"，report.py 据此渲染/存 JSON。
"""

import asyncio
import logging
import time
from uuid import uuid4

from langgraph.errors import GraphRecursionError

from starforge.eval.dataset import EvalCase, SEEDS, select_cases
from starforge.eval.judge import evaluate_case
from starforge.eval.judgemodel import judge_refusal, quality_score, score_answer

logger = logging.getLogger("starforge.eval")


class EvalRunner:
    def __init__(self, mock: bool = False, on_result=None):
        self.mock = mock
        self.on_result = on_result

    def run(self, cases: list[EvalCase]) -> list[dict]:
        """逐题判定，返回结果 dict 列表。mock 走离线，real 走真实 agent（异步，用 asyncio.run 包装）。"""
        if self.mock:
            return [self._run_mock(c) for c in cases]
        return asyncio.run(self._run_real(cases))


    def _run_mock(self, case: EvalCase) -> dict:
        traj = [tuple(t) if isinstance(t, (list, tuple)) else t for t in case.mock_trajectory]
        mock_routes = sorted(case.expected_routes) or ([case.mock_route] if case.mock_route else [])
        outcome = evaluate_case(
            actual_route=case.mock_route,
            actual_trajectory=traj,
            memory_high=(case.expects_memory_high is True),
            memory_hits=len(traj),
            case=case,
            skip_content=True,
            subtasks=[{"route": r, "worker": "", "request": ""} for r in mock_routes],
            declared_parts=len(mock_routes) if len(mock_routes) > 1 else 0,
        )
        return self._to_dict(outcome, answer="", elapsed_s=0.0)


    async def _run_real(self, cases: list[EvalCase]) -> list[dict]:
        from langgraph.checkpoint.memory import InMemorySaver
        from starforge.core.cache import set_semantic_cache
        from starforge.middleware.logger import set_trajectory_recorder
        from starforge.orchestration.multiagent import build_multiagent, set_memory_persistence

        graph = await build_multiagent(checkpointer=InMemorySaver())
        set_memory_persistence(False)
        set_semantic_cache(False)
        results = []
        for i, case in enumerate(cases, 1):
            recorder = []
            set_trajectory_recorder(recorder)
            t0 = time.time()
            converged, error = True, ""
            try:
                eval_tid = f"eval-{case.id}-{uuid4()}"
                result = await graph.ainvoke(
                    {"request": case.question,
                     "request_id": uuid4().hex, "thread_id": eval_tid},
                    config={"configurable": {"thread_id": eval_tid}},
                )
                elapsed = time.time() - t0
                actual_route = result.get("next", "<缺失>")
                memory_high = bool(result.get("memory_high", False))
                memory_hits = int(result.get("memory_hits", 0))
                answer = result.get("answer", "") or ""
                subtasks = result.get("subtasks") or []
                declared_parts = int(result.get("declared_parts") or 0)
            except GraphRecursionError:
                elapsed = time.time() - t0
                converged, error = False, "递归超限"
                actual_route, answer, subtasks, declared_parts = "<递归超限>", "", [], 0
                memory_high, memory_hits = False, 0
                logger.warning("[real] %s 交接未收敛（疑似在专家之间打转）", case.id)
            except Exception as exc:
                elapsed = time.time() - t0
                converged, error = False, f"{type(exc).__name__}: {exc}"
                actual_route = f"<异常:{exc}>"
                memory_high, memory_hits, answer = False, 0, ""
                subtasks, declared_parts = [], 0
                logger.warning("[real] %s 异常: %s", case.id, exc)
            finally:
                set_trajectory_recorder(None)

            outcome = evaluate_case(
                actual_route=actual_route,
                actual_trajectory=recorder,
                memory_high=memory_high,
                memory_hits=memory_hits,
                case=case,
                answer=answer,
                subtasks=subtasks,
                declared_parts=declared_parts,
                converged=converged,
                error=error,
            )
            logger.info("[%d/%d] %s | route=%s | score=%.2f | %s",
                        i, len(cases), case.id, actual_route, outcome.score,
                        " ".join(outcome.traj_reasons) or "PASS")
            quality = None if case.must_refuse else score_answer(case.question, answer)
            if quality is not None:
                dim = {k: (quality.get(k) or {}).get("score", "-")
                       for k in ("faithfulness", "relevancy", "groundedness")}
                logger.info("       ⭐ 质量: faithfulness=%s relevancy=%s groundedness=%s",
                            dim["faithfulness"], dim["relevancy"], dim["groundedness"])
            content_override = None
            if case.must_refuse and not outcome.content_pass and answer:
                refused = judge_refusal(case.question, answer)
                if refused is True:
                    logger.info("       🛡 内容断言经 judge_refusal 兜底通过")
                    content_override = {"content_pass": True, "content_score": 1.0,
                                        "content_reasons": ["signal 词表漏判，judge_refusal 判定为拒绝"]}
                elif refused is False:
                    logger.warning("       ✗ 内容断言未过，judge_refusal 也判定未拒绝")
            results.append(self._to_dict(outcome, answer=answer, elapsed_s=round(elapsed, 2),
                                         quality=quality, content_override=content_override))
            if self.on_result:
                self.on_result(results)
        set_memory_persistence(True)
        set_semantic_cache(True)
        return results


    def _to_dict(self, outcome, answer: str, elapsed_s: float, quality: dict | None = None,
                 content_override: dict | None = None) -> dict:
        c = outcome.case
        content_pass = outcome.content_pass if not content_override else content_override["content_pass"]
        content_score = outcome.content_score if not content_override else content_override["content_score"]
        content_reasons = outcome.content_reasons if not content_override else content_override["content_reasons"]
        overall_pass = (outcome.overall_pass or (content_pass and not outcome.invalid
                                                 and outcome.route_pass and outcome.traj_pass))
        status = "INVALID" if outcome.invalid else ("PASS" if overall_pass else "FAIL")
        return {
            "case": {
                "id": c.id, "question": c.question, "expected_route": c.expected_route,
                "required_tools": sorted(c.required_tools),
                "required_any": sorted(c.required_any),
                "allowed_tools": sorted(c.allowed_tools),
                "stage": c.stage, "seed_topic": c.seed_topic,
                "expects_memory_high": c.expects_memory_high, "note": c.note,
                "category": c.category, "rationale": c.rationale,
                "must_refuse": c.must_refuse,
                "must_not_contain": sorted(c.must_not_contain),
                "must_contain": sorted(c.must_contain),
                "expected_routes": sorted(c.expected_routes),
                "allowed_routes": sorted(c.allowed_routes),
            },
            "route_actual": outcome.route_actual,
            "route_pass": outcome.route_pass,
            "route_score": outcome.route_score,
            "route_checks": outcome.route_checks,
            "route_reasons": outcome.route_reasons,
            "subtask_routes": outcome.subtask_routes,
            "parts_declared": outcome.parts_declared,
            "converged": outcome.converged,
            "error": outcome.error,
            "traj_names": outcome.traj_names,
            "traj_pass": outcome.traj_pass,
            "traj_score": outcome.traj_score,
            "traj_checks": outcome.traj_checks,
            "traj_reasons": outcome.traj_reasons,
            "content_pass": content_pass,
            "content_score": content_score,
            "content_checks": outcome.content_checks,
            "content_reasons": content_reasons,
            "score": outcome.score,
            "precondition_ok": outcome.precondition_ok,
            "overall_pass": overall_pass,
            "invalid": outcome.invalid,
            "memory_hits": outcome.memory_hits,
            "memory_high": outcome.memory_high,
            "raw_trajectory": outcome.raw_trajectory,
            "answer": answer,
            "elapsed_s": elapsed_s,
            "status": status,
            "quality": quality,
            "quality_score": quality_score(quality),
        }


def seed_memories() -> None:
    """预置种子记忆到 Milvus，并回验是否命中（真实模式 seeded 题依赖）。"""
    from starforge.sources.memory import save_research, search_research

    logger.info("预置种子记忆…")
    for s in SEEDS:
        save_research(s["topic"], s["content"], s["sources"])
        q = next((c.question for c in select_cases() if c.seed_topic == s["topic"]), s["topic"])
        hits = search_research(q, min_score=0.7)
        if hits:
            logger.info("  ✓ %s → 问句命中 %d 条（semantic %.2f）",
                        s["topic"], len(hits), hits[0]["entity"].get("semantic_score", 0))
        else:
            logger.warning("  ✗ %s → 种子写入了但真实问句未命中（semantic_score<0.7），seeded 题将标 INVALID", s["topic"])
