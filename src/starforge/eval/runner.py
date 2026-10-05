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
        # 每题判完立刻回调一次（run.py 用它增量落盘）。上一次实测：跑到第 11 题撞
        # 402 余额不足，异常冒到顶层，而 persist() 只在全部跑完才调 → 整轮结果全丢。
        self.on_result = on_result

    def run(self, cases: list[EvalCase]) -> list[dict]:
        """逐题判定，返回结果 dict 列表。mock 走离线，real 走真实 agent（异步，用 asyncio.run 包装）。"""
        if self.mock:
            return [self._run_mock(c) for c in cases]
        return asyncio.run(self._run_real(cases))

    # ── mock：纯判定，不触网 ──

    def _run_mock(self, case: EvalCase) -> dict:
        # 用一个失败的路由 + 空轨迹也能测——但 mock 的意义是"判定引擎正确"，
        # 所以理想情况下 mock_metadata 应设计成预期通过。这里如实用 mock 数据。
        traj = [tuple(t) if isinstance(t, (list, tuple)) else t for t in case.mock_trajectory]
        # 假装交接序列就等于题目期望的那几个专家：mock 的职责是"判定引擎自洽"，
        # 所以喂**预期正确**的数据，让 --mock 能验出判定逻辑本身写没写错。
        # 失败路径（少派/多派/不收敛）由 tests/eval/ 的单测覆盖，不烧 LLM。
        mock_routes = sorted(case.expected_routes) or ([case.mock_route] if case.mock_route else [])
        outcome = evaluate_case(
            actual_route=case.mock_route,
            actual_trajectory=traj,
            memory_high=(case.expects_memory_high is True),
            memory_hits=len(traj),
            case=case,
            skip_content=True,  # mock 无真实回答，内容断言跳过（只验框架）
            subtasks=[{"route": r, "worker": "", "request": ""} for r in mock_routes],
            declared_parts=len(mock_routes) if len(mock_routes) > 1 else 0,
        )
        return self._to_dict(outcome, answer="", elapsed_s=0.0)

    # ── real：真实调用 agent ──

    async def _run_real(self, cases: list[EvalCase]) -> list[dict]:
        from langgraph.checkpoint.memory import InMemorySaver
        from starforge.core.cache import set_semantic_cache
        from starforge.middleware.logger import set_trajectory_recorder
        from starforge.orchestration.multiagent import build_multiagent, set_memory_persistence

        # 测评每题独立会话、跑完即弃，用内存 saver——不写持久化 Redis（避免大量 checkpoint 污染）
        graph = await build_multiagent(checkpointer=InMemorySaver())
        # 关闭记忆沉淀：防止测评答案写进长期记忆库（Milvus），否则下次同题会命中记忆、
        # 走"记忆版"不联网、导致轨迹断言失败（结果 flaky/失真）。测评结束恢复。
        set_memory_persistence(False)
        # 再关语义缓存（L1 qa:* + L3 semantic:*）：它同样是跨题共享的。
        # 实测踩到：第 1~3 题与第 11 题同主题，研究员的第一个搜索词就是**用户原句**
        # （提示词要求），与第 11 题问句相似度 0.767 > 0.7 → 命中 L3 缓存并注入
        # "以下是此前搜索到的资料"，而 teach 提示词写着"记忆已覆盖就别搜索" →
        # 第 11 题零工具调用、轨迹断言失败。`--clean-redis` 挡不住（只在开跑前清一次，
        # 缓存是在这轮期间被填进去的）。
        set_semantic_cache(False)
        results = []
        for i, case in enumerate(cases, 1):
            recorder = []
            set_trajectory_recorder(recorder)   #中间件开始往这个 list 追加每个工具调用。
            t0 = time.time()
            converged, error = True, ""
            try:
                eval_tid = f"eval-{case.id}-{uuid4()}"
                result = await graph.ainvoke(
                    {"request": case.question,
                     "request_id": uuid4().hex, "thread_id": eval_tid},
                    config={"configurable": {"thread_id": eval_tid}},  #每题独立会话
                )
                elapsed = time.time() - t0
                actual_route = result.get("next", "<缺失>")
                memory_high = bool(result.get("memory_high", False))
                memory_hits = int(result.get("memory_hits", 0))
                answer = result.get("answer", "") or ""
                subtasks = result.get("subtasks") or []
                declared_parts = int(result.get("declared_parts") or 0)
            except GraphRecursionError:
                # **必须排在 except Exception 之前**。递归超限单拎出来：它是"在几个专家
                # 之间打转"这个**新引入**的失败模式，而团队子图的交接循环正是本轮改造
                # 唯一的无界环节（终止条件由模型决定，只有 TEAM_RECURSION_LIMIT 兜底）。
                # 混进通用异常里，排查时会以为是网络/余额问题。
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
                set_trajectory_recorder(None)  # 停止录制，挡住仍在跑的 background 记忆线程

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
            # 质量评判：拒绝类题（must_refuse）跳过三维打分（relevancy 会惩罚正确拒绝），
            # 由内容断言（content verdict）顶替；普通题正常调 judge 三维。
            quality = None if case.must_refuse else score_answer(case.question, answer)
            if quality is not None:
                # judge 某次可能漏返回某个维度（实测 KeyError 崩掉过整个 57 题跑到第
                # 16 题的结果）—— 与 quality_score 同款容忍：缺的维度打 "-"，
                # 评分照常落盘，不能让一行日志毁掉全量测评。
                dim = {k: (quality.get(k) or {}).get("score", "-")
                       for k in ("faithfulness", "relevancy", "groundedness")}
                logger.info("       ⭐ 质量: faithfulness=%s relevancy=%s groundedness=%s",
                            dim["faithfulness"], dim["relevancy"], dim["groundedness"])
            # 拒绝兜底：must_refuse 题信号词漏判（如拒绝语措辞不在词表）时，用 judge_refusal
            # 二次确认。判为拒绝 → 覆盖 content 判定为通过（只在 real 有真实 answer 时）。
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
        set_memory_persistence(True)  # 测评结束恢复记忆沉淀
        set_semantic_cache(True)
        return results

    # ── 构造结果 dict（report / persist 共用） ──

    def _to_dict(self, outcome, answer: str, elapsed_s: float, quality: dict | None = None,
                 content_override: dict | None = None) -> dict:
        c = outcome.case
        # 兜底覆盖：judge_refusal 判为拒绝时，把 content 判定改写为通过
        content_pass = outcome.content_pass if not content_override else content_override["content_pass"]
        content_score = outcome.content_score if not content_override else content_override["content_score"]
        content_reasons = outcome.content_reasons if not content_override else content_override["content_reasons"]
        # overall_pass/status 随 content_pass 兜底同步（route+traj+前置仍须成立）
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
            # 观测值（不是题目属性）：实际交接序列 / 声明的部分数 / 有没有跑完。
            # 落进 JSON 是为了下次排查看得见"到底派了谁"，不用重跑一小时。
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
        # 种子存中文原文：写入链路已是逐字存原文（见 memory.save_research），
        # 不再有 LLM 改写成英文的环节，中文问句与记忆的语义距离不会被拉开。
        save_research(s["topic"], s["content"], s["sources"])
        # 用该主题对应的真实问句回验（而非 topic 短标签）——短标签中文 embedding
        # 相似度偏低，只有真实问句才对齐启动条件。回验从 CASES 找 seed_topic 对应 question。
        # next(...)：从 CASES 里找 seed_topic 对应的那个真实问句回验
        q = next((c.question for c in select_cases() if c.seed_topic == s["topic"]), s["topic"])
        hits = search_research(q, min_score=0.7)
        if hits:
            logger.info("  ✓ %s → 问句命中 %d 条（semantic %.2f）",
                        s["topic"], len(hits), hits[0]["entity"].get("semantic_score", 0))
        else:
            logger.warning("  ✗ %s → 种子写入了但真实问句未命中（semantic_score<0.7），seeded 题将标 INVALID", s["topic"])
