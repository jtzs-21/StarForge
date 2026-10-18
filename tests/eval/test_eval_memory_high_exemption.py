"""`must_have_sources` 必须豁免 memory_high（离线）。"""

from starforge.eval.dataset import EvalCase
from starforge.eval.judge import evaluate_content

def _case(**kw):
    base = dict(id="t", question="q", expected_route="research", must_have_sources=True)
    base.update(kw)
    return EvalCase(**base)

NO_SOURCES = "# 标题\n\n## 主要发现\n火星南极冰下没有确证液态水。\n"

def test_memory_high_exempts_source_assertion():
    """记忆版回答（无搜索工具）不追究 URL 来源。"""
    v = evaluate_content(_case(), NO_SOURCES, memory_high=True)
    assert v.passed is True, f"记忆版被误判: {v.reasons}"
    chk = next(c for c in v.checks if c.name == "has_sources")
    assert chk.passed and "豁免" in chk.detail

def test_non_memory_high_still_requires_sources():
    """非记忆版（有搜索工具）仍然必须列来源 —— 豁免不能变成"这条断言没用"。"""
    v = evaluate_content(_case(), NO_SOURCES, memory_high=False)
    assert v.passed is False
    assert any("来源" in r for r in v.reasons)
