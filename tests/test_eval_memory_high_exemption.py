"""`must_have_sources` 必须与证据门控一样豁免 memory_high（离线）。

**这是我引入过一个真实错误的回归测试**：加了"研究类回答必须列来源"之后，
一轮重跑里 `v2-research-10` 被判失败，理由"未列出任何来源 URL" ——
但那题本轮 memory_high=True（命中 4 条记忆），走的是**禁用搜索工具**的记忆版 agent，
它的提示词明确要求"来源一律标注'长期记忆'或省略"。**按定义不可能有 URL。**
把一条正常路径判成失败。

`evidence.assess()` 里早就有这条豁免；数据集断言忘了镜像它 —— 同一规则写在两处，
漏了一处。这个测试把两处钉在一起。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.eval.dataset import EvalCase  # noqa: E402
from starforge.eval.judge import evaluate_content  # noqa: E402
from starforge.evidence import assess  # noqa: E402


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


def test_exemption_matches_evidence_gate():
    """两处规则必须一致：证据门控豁免 memory_high，数据集断言也必须豁免。

    这条断言看起来很绕，但它防的是"同一规则写在两处、只改一处"这类bug ——
    上面那个真实错误就是这么来的。
    """
    gate_ok, _ = assess(route="research", memory_high=True, tool_names=[], answer=NO_SOURCES)
    content = evaluate_content(_case(), NO_SOURCES, memory_high=True)
    assert gate_ok is True and content.passed is True, "门控与断言对 memory_high 的处理不一致"


def test_default_is_not_memory_high():
    """默认按"非记忆版"处理 —— 忘了传参数时应当从严，而不是默默豁免。"""
    v = evaluate_content(_case(), NO_SOURCES)
    assert v.passed is False
