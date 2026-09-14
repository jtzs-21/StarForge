"""`must_have_sources`：研究类回答必须列出 URL 来源（离线，不调 LLM、不触网）。

判据必须是**真 URL**，不能用 `"来源" in answer` 之类的近似 —— 记忆版回答与观星计划的
"来源"是「长期记忆」「Skyfield 星历计算」这类不含 URL 的字符串。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.eval.dataset import EvalCase, _parse_case  # noqa: E402
from starforge.eval.judge import evaluate_content  # noqa: E402


def _case(**kw):
    base = dict(id="t", question="q", expected_route="research")
    base.update(kw)
    return EvalCase(**base)


REPORT = "# 标题\n\n## 主要发现\n大红斑是反气旋风暴。\n\n## 📚 来源\n- NASA - https://science.nasa.gov/x\n"


def test_sources_present_passes():
    v = evaluate_content(_case(must_have_sources=True), REPORT)
    assert v.passed is True
    chk = next(c for c in v.checks if c.name == "has_sources")
    assert chk.passed and "1 条来源" in chk.detail


def test_sources_missing_fails():
    v = evaluate_content(_case(must_have_sources=True), "# 标题\n\n大红斑是反气旋风暴。\n")
    assert v.passed is False
    assert any("来源" in r for r in v.reasons)


def test_open_by_default():
    """不写这条断言时不得凭空要求来源（否则会误伤 teach/person/observe）。"""
    v = evaluate_content(_case(), "随便一段没有 URL 的回答")
    assert v.passed is True
    assert not any(c.name == "has_sources" for c in v.checks)


def test_fake_sources_do_not_count():
    """没有 URL 的伪来源不算来源。

    这条正是不能简单用 "http" in answer 或 "来源" in answer 的理由：
    记忆版回答与观星计划的来源是「长期记忆」「Skyfield 星历计算」这类字符串，
    它们不含 URL，不该被当成外部依据。
    """
    fake = "# 标题\n\n## 📚 来源\n- 长期记忆\n- Skyfield 星历计算（本地计算）\n"
    v = evaluate_content(_case(must_have_sources=True), fake)
    assert v.passed is False, "没有 URL 的伪来源被判成了有来源"


def test_yaml_field_is_parsed():
    c = _parse_case({"id": "x", "input": "q", "expected_route": "research",
                     "must_have_sources": True})
    assert c.must_have_sources is True
    c2 = _parse_case({"id": "y", "input": "q", "expected_route": "teach"})
    assert c2.must_have_sources is False
