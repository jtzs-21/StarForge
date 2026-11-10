"""AgentEvals 工具调用匹配适配；业务路由约束仍由 judge.py 负责。"""

import json
from collections import Counter
from functools import lru_cache


def calls_of(trajectory: list) -> list[dict]:
    return [{"name": t[0], "args": t[1] if len(t) > 1 else {}}
            if isinstance(t, (tuple, list)) else {**t, "args": t.get("args", {})}
            for t in trajectory]


def messages_of(calls: list[dict]) -> list[dict]:
    return [{"role": "assistant", "content": "", "tool_calls": [{"type": "function",
             "id": f"call_{i}", "function": {"name": c["name"],
             "arguments": json.dumps(c.get("args", {}), ensure_ascii=False)}}]}
            for i, c in enumerate(calls)]


@lru_cache(maxsize=16)
def _matcher(mode, args_mode):
    from agentevals.trajectory.match import create_trajectory_match_evaluator

    return create_trajectory_match_evaluator(trajectory_match_mode=mode,
                                              tool_args_match_mode=args_mode)


def trajectory_checks(actual: list, case, shared_tools: frozenset[str]) -> list[dict]:
    calls = [c for c in calls_of(actual) if c["name"] not in shared_tools]
    checks = []
    if case.tool_calls:
        # 忽略公共工具时也需一致地归一化参考，避免共享工具造成严格匹配假红。
        reference = [c for c in case.tool_calls if c["name"] not in shared_tools]
        result = _matcher(case.trajectory_match_mode, case.tool_args_match_mode)(
            outputs=messages_of([c for c in calls if c.get("status", "completed") == "completed"]),
            reference_outputs=messages_of(reference))
        checks.append({"name": "agentevals:" + result["key"], "passed": bool(result["score"]),
                       "detail": result.get("comment") or "比较实际工具调用及参数与参考调用"})
    if case.max_tool_calls is not None:
        checks.append({"name": "tool_call_budget", "passed": len(calls) <= case.max_tool_calls,
                       "detail": f"实际 {len(calls)} / 上限 {case.max_tool_calls}"})
    if case.max_tool_repeats is not None:
        counts = Counter((c["name"], json.dumps(c["args"], sort_keys=True, ensure_ascii=False)) for c in calls)
        maximum = max(counts.values(), default=0)
        checks.append({"name": "identical_tool_budget", "passed": maximum <= case.max_tool_repeats,
                       "detail": f"相同名称及参数最多 {maximum} 次 / 上限 {case.max_tool_repeats}"})
    return checks
