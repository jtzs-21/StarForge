"""测评判定：路由正确性 + 工具轨迹符合性。

轨迹判定用「集合语义」（非精确顺序），因为：
- LLM 搜索次数 1~6 不定
- review 重试会重复搜索
- fetch_web_page 是可选动作（摘要不够才抓原文）

用 required / required_any / allowed 三个断言解耦「必须出现哪些」与「不得多出哪些」。

每个断言记一条 check，部分得分 score=通过项/总项（仿 sh-agent 的 JudgeResult），
这样能看出"错了几项"而非只有全对/全错。
"""

from dataclasses import dataclass, field
from typing import Any, Mapping

from starforge.eval.dataset import EvalCase

# 后台记忆线程专用工具：memory_creator/memory_updater 才会调用它们，
# 与专家回答策略（该不该联网）无关，一律从轨迹剔除，避免污染判定。
MEMORY_TOOLS = frozenset({"memory_save", "memory_search"})


@dataclass
class RouteVerdict:
    passed: bool
    reason: str = ""
    score: float = 0.0  # 命中=1，否则 0


@dataclass
class TrajectoryCheck:
    """一条轨迹断言的结果。"""

    name: str       # 检查名，如 "required:search_web" / "forbidden:observe_sky"
    passed: bool
    detail: str = ""


@dataclass
class TrajectoryVerdict:
    passed: bool
    score: float = 1.0  # 通过项/总项；无 check 时 1.0
    checks: list[TrajectoryCheck] = field(default_factory=list)
    names: frozenset[str] = frozenset()   # 剔除记忆工具后的工具名集合
    missing_required: frozenset[str] = frozenset()
    missing_any: bool = False
    forbidden: frozenset[str] = frozenset()
    reasons: list[str] = field(default_factory=list)


@dataclass
class CaseOutcome:
    case: EvalCase
    route_pass: bool
    route_actual: str
    traj_pass: bool
    traj_names: list[str]
    traj_reasons: list[str]
    precondition_ok: bool                      # expects_memory_high 与实测一致
    overall_pass: bool
    route_score: float = 0.0
    traj_score: float = 0.0
    traj_checks: list[dict] = field(default_factory=list)
    score: float = 0.0                          # 综合分 = (route + traj) / 2
    invalid: bool = False                       # 前置不成立（配置问题），非真实 bug
    memory_hits: int = 0
    memory_high: bool = False
    raw_trajectory: list = field(default_factory=list)
    answer: str = ""
    elapsed_s: float = 0.0
    note: str = ""


def clean_actual(actual: list) -> frozenset[str]:
    """去掉后台记忆线程的工具调用，只留下专家回答策略的工具名集合。"""
    names = set()
    for item in actual:
        # 中间件记录格式：(tool_name, args_dict, elapsed)
        name = item[0] if isinstance(item, (tuple, list)) else getattr(item, "name", "")
        if name and name not in MEMORY_TOOLS:
            names.add(name)
    return frozenset(names)


def evaluate_route(actual_route: str, case: EvalCase) -> RouteVerdict:
    ok = bool(actual_route) and actual_route == case.expected_route
    return RouteVerdict(ok, "" if ok else f"实际路由={actual_route or '<缺失>'}", 1.0 if ok else 0.0)


def evaluate_trajectory(actual: list, case: EvalCase) -> TrajectoryVerdict:
    """按集合语义判定轨迹，逐项记 check + 部分得分。

    pass ⇔ required_tools⊆names ∧ (required_any==∅ ∨ required_any∩names≠∅) ∧ names⊆allowed_tools
    无任何 check（allowed=∅ 且无 required）→ 视为零工具，全部通过，score=1.0。
    """
    names = clean_actual(actual)

    checks: list[TrajectoryCheck] = []
    reasons = []

    # ① 每个 required_tools 单独一项：必须出现
    for tool in sorted(case.required_tools):
        ok = tool in names
        checks.append(TrajectoryCheck(f"required:{tool}", ok, "已调用" if ok else "未调用"))
        if not ok:
            reasons.append(f"缺少必用工具 {tool}")

    # ② required_any 一项：至少出现其一
    if case.required_any:
        hit = case.required_any & names
        ok = bool(hit)
        checks.append(TrajectoryCheck(
            f"required_any:{'+'.join(sorted(case.required_any))}",
            ok, "命中" + ",".join(sorted(hit)) if ok else "未使用任一",
        ))
        if not ok:
            reasons.append(f"未使用任一 {sorted(case.required_any)}")

    # ③ 每个 forbidden（超出 allowed）单独一项：不得出现
    forbidden = frozenset(names - set(case.allowed_tools))
    for tool in sorted(forbidden):
        checks.append(TrajectoryCheck(f"forbidden:{tool}", False, "不应出现的工具"))
    if forbidden:
        reasons.append(f"使用不应出现的工具 {sorted(forbidden)} (实际={sorted(names)})")

    # 无 check：allowed=∅ 且无任何 required → 期望零工具，实际必须为空才过
    if not checks:
        ok = not names
        checks.append(TrajectoryCheck("zero_tools", ok,
                                      "零工具（符合）" if ok else f"不应有工具，实际={sorted(names)}"))
        if not ok:
            reasons.append(f"不应调用工具，实际={sorted(names)}")

    passed = all(c.passed for c in checks)
    score = sum(1 for c in checks if c.passed) / len(checks) if checks else 1.0

    return TrajectoryVerdict(
        passed=passed,
        score=score,
        checks=checks,
        names=names,
        missing_required=frozenset(set(case.required_tools) - set(names)),
        missing_any=bool(case.required_any) and not (case.required_any & names),
        forbidden=forbidden,
        reasons=reasons,
    )


def evaluate_case(
    actual_route: str,
    actual_trajectory: list,
    memory_high: bool,
    memory_hits: int,
    case: EvalCase,
) -> CaseOutcome:
    """综合判断一道题的路由 + 轨迹 + 前置条件。"""
    route = evaluate_route(actual_route, case)
    traj = evaluate_trajectory(actual_trajectory, case)

    # 前置条件：expects_memory_high 与实测是否一致。不一致 → 视为配置/环境问题（INVALID），
    # 而非 agent 真实 bug（如冷库题但库恰好已有该主题命中记忆）。
    precondition_ok = (
        case.expects_memory_high is None
        or case.expects_memory_high == memory_high
    )
    overall = route.passed and traj.passed and precondition_ok
    invalid = not precondition_ok
    combined = (route.score + traj.score) / 2

    return CaseOutcome(
        case=case,
        route_pass=route.passed,
        route_actual=actual_route,
        route_score=route.score,
        traj_pass=traj.passed,
        traj_names=sorted(traj.names),
        traj_reasons=traj.reasons,
        traj_score=traj.score,
        traj_checks=[{"name": c.name, "passed": c.passed, "detail": c.detail} for c in traj.checks],
        precondition_ok=precondition_ok,
        overall_pass=overall,
        score=combined,
        invalid=invalid,
        memory_hits=memory_hits,
        memory_high=memory_high,
        raw_trajectory=actual_trajectory,
        answer="",
        note=case.note,
    )
