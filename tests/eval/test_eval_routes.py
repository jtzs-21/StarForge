"""多路由断言（全部离线，不调 LLM、不触网）。"""

import pytest

from starforge.eval.dataset import EvalCase, _parse_case, _validate_case, CASES
from starforge.eval.judge import evaluate_route


def _case(**kw):
    base = dict(id="t", question="q", expected_route="research")
    base.update(kw)
    return EvalCase(**base)


def _subs(*routes):
    return [{"route": r, "worker": r, "request": ""} for r in routes]


# ── 老路径：单意图题一字不变 ──────────────────────────────────────────────

def test_legacy_exact_route_unchanged():
    """单值精确匹配的行为与改造前逐字一致 —— 不传 subtasks 时也必须照旧工作。"""
    assert evaluate_route("research", _case()).passed is True
    v = evaluate_route("teach", _case())
    assert v.passed is False
    assert "实际路由=teach" in v.reason
    assert evaluate_route("", _case()).passed is False, "缺失路由不该算通过"


def test_single_intent_not_split():
    """单意图题多派一个专家 → 点名报出来。"""
    v = evaluate_route("research", _case(), subtasks=_subs("research", "observe"))
    assert v.passed is False
    assert any(c.name == "single_intent_not_split" for c in v.checks), v.checks
    assert any("单意图被拆成 2 次交接" in r for r in v.reasons), v.reasons


# ── 集合断言：该派的都派了 / 没多派 ───────────────────────────────────────

def test_expected_routes_names_every_missing_expert():
    """少派了哪个专家要**点名**，而不是让人去工具轨迹里猜。"""
    case = _case(id="c", expected_route="", expected_routes=frozenset({"research", "observe"}))
    v = evaluate_route("research", case, subtasks=_subs("research"))
    assert v.passed is False
    assert any("少派了 observe" in r for r in v.reasons), v.reasons
    assert v.missing_routes == frozenset({"observe"})


def test_expected_routes_is_order_independent():
    """顺序无关：先 observe 后 research 与反过来**同等通过**。"""
    case = _case(id="c", expected_route="", expected_routes=frozenset({"research", "observe"}))
    for seq in (("research", "observe"), ("observe", "research")):
        v = evaluate_route(seq[0], case, subtasks=_subs(*seq), declared_parts=2)
        assert v.passed is True, (seq, v.reasons)


def test_allowed_routes_names_every_extra_expert():
    case = _case(id="c", expected_route="", expected_routes=frozenset({"research"}),
                 allowed_routes=frozenset({"research"}))
    v = evaluate_route("research", case, subtasks=_subs("research", "chatbot"), declared_parts=2)
    assert v.passed is False
    assert any("多派了 chatbot" in r for r in v.reasons), v.reasons


def test_repeats_do_not_count_as_extra_routes():
    """集合语义：同一专家被派两次折叠成一个 —— 合法的"让它再来一次"不该假红。"""
    case = _case(id="c", expected_route="", expected_routes=frozenset({"research", "observe"}),
                 allowed_routes=frozenset({"research", "observe"}))
    v = evaluate_route("research", case, subtasks=_subs("research", "observe", "research"),
                       declared_parts=2)
    assert v.passed is True, v.reasons


def test_unknown_worker_route_is_not_silently_invisible():
    """worker 名没登记在路由表里时，这次交接**必须报出来**。"""
    case = _case(id="c", expected_route="", expected_routes=frozenset({"research"}),
                 allowed_routes=frozenset({"research"}))
    v = evaluate_route("research", case, subtasks=_subs("research", ""), declared_parts=2)
    assert v.passed is False
    assert any(c.name == "route_unknown" for c in v.checks), v.checks
    assert any("没登记路由" in r for r in v.reasons), v.reasons


# ── 结构性不变量 ──────────────────────────────────────────────────────────

def test_handoff_count_capped():
    """交接次数超过 MAX_SUBTASKS → 红：说明夹取没生效，成本会失控。"""
    from starforge.orchestration.multiagent import MAX_SUBTASKS

    # 上限可以是任意值，所以按需循环取标签，不能只切前 5 个
    labels = "research observe data chatbot celebrity".split()
    seq = tuple(labels[i % len(labels)] for i in range(MAX_SUBTASKS + 1))
    v = evaluate_route("research", _case(), subtasks=_subs(*seq))
    assert v.passed is False
    assert any(f"handoffs_max:{MAX_SUBTASKS}" == c.name for c in v.checks), v.checks


def test_multi_part_must_be_declared():
    """真的派了 ≥2 个专家却没声明多部分 → 红。"""
    case = _case(id="c", expected_route="", expected_routes=frozenset({"research", "observe"}))
    v = evaluate_route("research", case, subtasks=_subs("research", "observe"), declared_parts=0)
    assert v.passed is False
    assert any(c.name == "parts_declared" for c in v.checks), v.checks
    # 声明了就绿
    v2 = evaluate_route("research", case, subtasks=_subs("research", "observe"), declared_parts=2)
    assert v2.passed is True, v2.reasons
    # 单部分请求**不该**要求声明（否则每题都要声明，等于没约束）
    v3 = evaluate_route("research", _case(), subtasks=_subs("research"), declared_parts=0)
    assert v3.passed is True, v3.reasons


def test_route_assertions_are_not_exempted_by_memory_high():
    """路由断言**没有** memory_high 豁免 —— 与工具断言有意不对称。"""
    from starforge.eval.judge import evaluate_case

    case = _case(id="c", expected_route="", expected_routes=frozenset({"observe"}),
                 allowed_tools=frozenset())
    out = evaluate_case("research", [], True, 1, case, answer="x",
                        subtasks=_subs("research"), declared_parts=0)
    assert out.route_pass is False, "路由断言被记忆命中豁免了"
    assert out.traj_pass is True, "工具断言本该被豁免"


# ── 公共工具：剔掉，但不削弱反向断言 ────────────────────────────────────────

def test_shared_tool_does_not_trip_the_forbidden_check():
    """公共工具（每个专家都有的日历）不该被判成"使用了不应出现的工具"。"""
    from starforge.eval.judge import evaluate_trajectory

    case = _case(allowed_tools=frozenset({"observe_sky"}))
    traj = [("observe_sky", {}, 0.5), ("get_date_info", {}, 0.0)]
    v = evaluate_trajectory(traj, case)
    assert v.passed is True, v.reasons


def test_shared_tool_filter_does_not_weaken_the_forbidden_check():
    """但**真正属于别的专家**的工具仍然要抓出来 —— 剔除公共工具不是放水。"""
    from starforge.eval.judge import evaluate_trajectory

    case = _case(allowed_tools=frozenset({"observe_sky"}))
    traj = [("observe_sky", {}, 0.5), ("get_date_info", {}, 0.0), ("nasa_neo", {}, 0.3)]
    v = evaluate_trajectory(traj, case)
    assert v.passed is False
    assert v.forbidden == frozenset({"nasa_neo"}), v.forbidden


def test_shared_tools_really_are_shared():
    """`SHARED_TOOLS` 的定义前提：这些工具**每个用工具的专家都有**。"""
    import re

    from starforge.eval.judge import SHARED_TOOLS

    src = open("src/starforge/orchestration/agents.py", encoding="utf-8").read()
    for name in ("build_researcher", "build_observer", "build_data_researcher",
                 "build_science_teacher", "build_celebrity"):
        body = src.split(f"def {name}(", 1)[1].split("\ndef ", 1)[0]
        m = re.search(r"tools=\[(.*?)\]", body, re.S)
        assert m, f"{name} 里没找到工具集，断言失效了"
        for t in SHARED_TOOLS:
            assert t in m.group(1), f"{t} 不在 {name} 的工具集里（{m.group(1).strip()}）"


# ── 收敛性（新引入的风险：终止条件变成模型决定）────────────────────────────

def test_non_convergence_is_reported_with_its_cause():
    """没跑完要区分递归超限与别的异常（别把限流说成交接循环）。"""
    from starforge.eval.judge import evaluate_case

    case = _case()
    loop = evaluate_case("research", [], False, 0, case, converged=False, error="递归超限")
    assert loop.route_pass is False
    chk = next(c for c in loop.route_checks if c["name"] == "converged")
    assert "打转" in chk["detail"], chk

    net = evaluate_case("research", [], False, 0, case, converged=False,
                        error="HTTPStatusError: 402 余额不足")
    chk2 = next(c for c in net.route_checks if c["name"] == "converged")
    assert "402" in chk2["detail"] and "打转" not in chk2["detail"], chk2


def test_converged_cases_get_no_extra_check():
    """通过题不追加 check —— 得分与 check 列表逐字节不变，才能和历史结论直接对比。"""
    from starforge.eval.judge import evaluate_case

    out = evaluate_case("research", [], False, 0, _case(), converged=True)
    assert not any(c["name"] == "converged" for c in out.route_checks)
    assert out.route_pass is True


# ── 数据集自检 ────────────────────────────────────────────────────────────

def test_route_fields_are_mutually_exclusive():
    """同时写 expected_route 与 expected_routes → 解析期就炸。"""
    with pytest.raises(ValueError, match="互斥"):
        _parse_case({"id": "x", "input": "q", "expected_route": "research",
                     "expected_routes": ["research", "observe"]})


def test_route_assertion_cannot_be_silently_disabled():
    """两个都不写 → 解析期就炸，而不是静默关掉路由检查还显示 PASS。"""
    with pytest.raises(ValueError, match="静默关掉"):
        _parse_case({"id": "x", "input": "q"})


def test_expected_routes_must_be_subset_of_allowed():
    """expected ⊄ allowed 是自相矛盾（既要求派又禁止派），解析期就炸。"""
    case = _case(id="x", expected_route="", expected_routes=frozenset({"research", "observe"}),
                 allowed_routes=frozenset({"research"}))
    with pytest.raises(ValueError, match="自相矛盾"):
        _validate_case(case)


def test_route_labels_must_be_route_labels_not_worker_names():
    """写 worker 名（chatbot）而不是路由标签（chat）→ 解析期就炸。"""
    with pytest.raises(ValueError, match="不认识的路由"):
        _parse_case({"id": "x", "input": "q", "expected_route": "",
                     "expected_routes": ["chatbot", "research"]})


def test_route_labels_match_the_orchestration_layer():
    """dataset 里的标签集合必须与 multiagent 的 worker→标签映射完全一致。"""
    from starforge.orchestration.multiagent import _WORKER_ROUTE
    from starforge.eval.dataset import ROUTE_LABELS

    assert ROUTE_LABELS == frozenset(_WORKER_ROUTE.values()), (
        ROUTE_LABELS, frozenset(_WORKER_ROUTE.values()))


def test_all_existing_cases_survive_the_new_rules():
    """现有题库在新规则下全部合法 —— 防止互斥/校验把老题写坏。"""
    assert len(CASES) >= 40, len(CASES)
    single = [c for c in CASES if c.expected_route]
    compound = [c for c in CASES if c.expected_routes]
    assert single and compound, (len(single), len(compound))
    for c in CASES:
        assert bool(c.expected_route) != bool(c.expected_routes), c.id
    # 复合题的 allowed_routes 必须写全（不写就管不住多派）
    for c in compound:
        assert c.allowed_routes, f"{c.id} 没写 allowed_routes"
