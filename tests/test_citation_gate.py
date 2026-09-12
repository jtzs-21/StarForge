"""引用核对与证据门控的集成（离线）。

`test_citations.py` 测纯函数；这里测**它真的改变了门控的判定**。
两者缺一不可：函数对但没接进 assess，洞还在。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.evidence import (  # noqa: E402
    assess, tool_urls_from_messages,
)

REAL = "https://science.nasa.gov/jupiter/great-red-spot/"
FAKE = "https://nature.com/articles/fabricated-2026"


class _Msg:
    def __init__(self, type="tool", name="", content=""):
        self.type = type
        self.name = name
        self.content = content


def _search_result(*urls):
    return "\n".join(f"- 标题{i}: {u}\n摘要" for i, u in enumerate(urls))


def _report(urls):
    return ("# 木星大红斑研究\n\n大红斑是反气旋风暴。\n\n## 📚 来源\n"
            + "\n".join(f"- 资料 - {u}" for u in urls))


# ── 检索池的抽取 ──────────────────────────────────────────────────────────

def test_tool_urls_only_from_successful_tools():
    from starforge.tools.contract import tool_failure
    msgs = [
        _Msg("tool", "search_web", _search_result(REAL)),
        _Msg("tool", "fetch_web_page", tool_failure("抓取", "403")),   # 失败 → 不算出处
        _Msg("ai"),
    ]
    urls = tool_urls_from_messages(msgs)
    assert REAL.rstrip("/") in urls
    assert not any("403" in u for u in urls)


def test_tool_urls_empty_without_tools():
    assert tool_urls_from_messages([]) == []
    assert tool_urls_from_messages([_Msg("ai", content="https://x.com")]) == []


# ── 核心：编造的引用必须能压过"工具调过" ─────────────────────────────────

def test_untraceable_citation_is_reported_not_blocked():
    """检索到了、但有几条来源不在本轮结果里 → **只报数，不拦**。

    实测依据（2026-09-12）：这类 URL 抓取返回 200，是**真的**，
    只是模型凭既有知识写的。确定性代码区分不了它与真编造，据此定罪会误伤正确答案。
    """
    ok, reason = assess(
        route="research", memory_high=False,
        tool_names=["search_web"], tool_urls=[REAL],
        answer=_report([REAL, FAKE]),
    )
    assert ok is True, f"误拦了: {reason}"
    assert "未能追溯" in reason and "1" in reason


def test_citation_that_matches_is_allowed():
    """引用能对上出处 → 放行，且理由里写出对上了几条（便于排查）。"""
    ok, reason = assess(
        route="research", memory_high=False,
        tool_names=["search_web"], tool_urls=[REAL],
        answer=_report([REAL]),
    )
    assert ok is True, reason
    assert "核对通过" in reason


def test_sources_without_any_retrieval_is_blocked():
    """主张有来源、却连一条检索记录都没有 → **硬拦**（无从追溯）。

    这是自我强化环的入口：没联网的回答带着"看起来有来源"的样子落库。
    """
    ok, reason = assess(
        route="research", memory_high=False,
        tool_names=["search_web"], tool_urls=[],
        answer=_report([FAKE]),
    )
    assert ok is False
    assert "无从追溯" in reason


def test_memory_high_exempts_citation_check():
    """记忆版回答不做引用核对：记忆正文里可能带着上一轮沉淀的 URL，
    那些 URL 本轮确实"检索不到"，但它们是**真的**（来自记忆库）。"""
    ok, reason = assess(
        route="research", memory_high=True,
        tool_names=[], tool_urls=[],
        answer=_report([FAKE]),
    )
    assert ok is True, reason


def test_teaching_route_still_exempt():
    """teach/person 不门控 —— 引用核对也不该把它们拦下来。"""
    ok, _ = assess(route="teach", memory_high=False, tool_names=["search_web"],
                   tool_urls=[REAL], answer=_report([FAKE]))
    assert ok is True


def test_strict_by_default_when_tool_urls_not_given():
    """不传 tool_urls 时**从严**：没有检索记录可对账 → 引用的来源无法验证 → 拦。

    刻意不设成"没传参数就跳过核对"：那会让任何一个忘记传的调用点静默失去这道检查
    （而且它正好是唯一能发现"搜到 A 却写 B"的检查）。宁可默认严、传错才放过，
    也不要默认放过、忘了传就静默失效 —— 与 memory_high 豁免那条测试同一个取向。
    """
    ok, reason = assess(route="research", memory_high=False,
                        tool_names=["search_web"], answer=_report([REAL]))
    assert ok is False, f"没传检索记录却放过了: {reason}"
    assert "无从追溯" in reason
