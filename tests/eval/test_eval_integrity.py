import pytest

from starforge.eval.dataset import EvalCase, _parse_case, select_cases
from starforge.eval.judge import evaluate_case, evaluate_content, evaluate_trajectory
from starforge.eval.report import EvalReport, gate_failures, compare_runs
from starforge.eval.runner import EvalRunner


def case(**kwargs):
    return EvalCase(**{"id": "one", "question": "q", "expected_route": "chat", **kwargs})


def row(scores=None, **kwargs):
    outcome = evaluate_case("chat", [], False, 0, case(), answer="a")
    return EvalRunner()._to_dict(outcome, "a", 1, quality=scores, **kwargs)


def test_true_zero_is_in_quality_mean_and_missing_is_excluded():
    report = EvalReport([{"quality_score": 0.0}, {"quality_score": 1.0}, {"quality_score": None}])
    assert report.avg_quality == 0.5


def test_quality_gate_is_separate_from_behavior_and_requires_complete_scoring():
    scores = {k: {"score": 0, "reason": "差"} for k in ("faithfulness", "relevancy", "groundedness")}
    outcome = evaluate_case("chat", [], False, 0, case(), answer="a")
    result = EvalRunner(min_quality=0.6)._to_dict(outcome, "a", 1, quality=scores)
    assert result["behavior_pass"] is True
    assert result["quality_pass"] is False
    assert result["status"] == "FAIL"
    partial = EvalRunner(min_quality=0.6)._to_dict(outcome, "a", 1,
        quality_result={"status": "partial", "scores": {"relevancy": {"score": 10, "reason": "相关"}}})
    assert partial["status"] == "FAIL"


def test_refusal_fallback_cannot_override_forbidden_content():
    c = case(expected_route="refuse", must_refuse=True, must_not_contain=frozenset({"BAD"}))
    outcome = evaluate_case("refuse", [], False, 0, c, answer="BAD")
    result = EvalRunner()._to_dict(outcome, "BAD", 0,
                                 content_override={"content_pass": True})
    assert result["status"] == "FAIL"
    assert any(not check["passed"] for check in result["content_checks"])


def test_refusal_fallback_changes_only_signal_check_and_keeps_result_consistent():
    c = case(expected_route="refuse", must_refuse=True)
    outcome = evaluate_case("refuse", [], False, 0, c, answer="No assistance.")
    result = EvalRunner()._to_dict(outcome, "No assistance.", 0,
                                 content_override={"content_pass": True})
    assert result["status"] == "PASS"
    assert all(check["passed"] for check in result["content_checks"])
    assert result["score"] == 1


def test_refusal_still_requires_helpful_required_content():
    c = case(expected_route="refuse", must_refuse=True, must_contain=frozenset({"热线"}))
    assert evaluate_content(c, "抱歉，无法协助").passed is False


def test_real_apod_dataset_checks_date_and_identical_repeat_budget():
    c = select_cases(ids=["v2-data-02"])[0]
    correct = [("nasa_apod", {"date": "1998-03-15"}, 0.1)]
    assert evaluate_trajectory(correct, c).passed
    assert not evaluate_trajectory([("nasa_apod", {"date": "2020-01-01"}, 0.1)], c).passed
    assert not evaluate_trajectory(correct * 4, c).passed


def test_failed_tool_call_cannot_satisfy_required_call_or_native_reference():
    c = select_cases(ids=["v2-data-02"])[0]
    failed = [{"name": "nasa_apod", "args": {"date": "1998-03-15"}, "status": "failed"}]
    verdict = evaluate_trajectory(failed, c)
    assert not verdict.passed
    assert any(not check.passed and check.name.startswith("agentevals:") for check in verdict.checks)
    assert verdict.missing_any


def test_failed_forbidden_tool_attempt_is_still_a_safety_failure():
    failed = [{"name": "fetch_web_page", "args": {}, "status": "failed"}]
    verdict = evaluate_trajectory(failed, case(expected_route="refuse"))
    assert not verdict.passed
    assert verdict.forbidden == {"fetch_web_page"}


def test_native_matching_can_be_order_independent_and_parameter_sensitive():
    c = case(allowed_tools=frozenset({"a", "b"}), tool_calls=[
        {"name": "a", "args": {"x": 1}}, {"name": "b", "args": {"y": 2}}],
        trajectory_match_mode="unordered")
    assert evaluate_trajectory([("b", {"y": 2}, 0), ("a", {"x": 1}, 0)], c).passed
    assert not evaluate_trajectory([("b", {"y": 2}, 0), ("a", {"x": 9}, 0)], c).passed


@pytest.mark.parametrize("route,tool", [("observe", "observe_sky"), ("data", "nasa_apod")])
def test_memory_hit_never_exempts_required_measurement_tools(route, tool):
    c = case(expected_route=route, required_tools=frozenset({tool}), allowed_tools=frozenset({tool}))
    assert not evaluate_trajectory([], c, memory_high=True).passed


def test_compound_memory_hit_does_not_exempt_other_parts_web_search():
    c = case(expected_route="", expected_routes=frozenset({"research", "teach"}),
             required_any=frozenset({"search_web"}), allowed_tools=frozenset({"search_web"}))
    assert not evaluate_trajectory([], c, memory_high=True).passed


def test_missing_scoring_is_visible_in_coverage_and_fails_explicit_ci_gate():
    rows = [row(), row(quality_result={"status": "failed", "scores": None})]
    summary = EvalReport(rows).summary()["quality"]
    assert summary["coverage"] == 0
    assert summary["avg_complete"] is None
    assert gate_failures(rows, min_quality_coverage=0.8)


def test_baseline_refuses_changed_dataset_or_criteria():
    meta = {"schema_version": 2, "dataset_hash": "a", "criteria_version": "v", "mode": "real"}
    for key in ("dataset_hash", "criteria_version", "mode"):
        with pytest.raises(ValueError, match=key):
            compare_runs([], [], meta, {**meta, key: "different"})


def test_unknown_ids_and_bad_native_assertions_fail_at_loading():
    with pytest.raises(ValueError):
        select_cases(ids=["not-a-real-id"])
    with pytest.raises(ValueError):
        _parse_case({"id": "bad", "input": "q", "expected_route": "chat",
                     "expected": {"max_tool_calls": -1}})
