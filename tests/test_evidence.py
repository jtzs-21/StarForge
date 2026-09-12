"""证据门控（全部离线，无 LLM、不触网）。

它断开的是一个**自我强化失败环**：无来源的回答落库 → 下次高置信命中 →
走禁用搜索的记忆版 agent → 又产出无来源内容 → 又落库。真实事故是新疆观星
那条记忆被反复引用，用户拿到过期数据。

所以这里每条测试都对着环路的一环：
  - 环路入口「没调工具也没来源」必须判 False（否则环继续转）；
  - 正常联网的回答必须判 True（否则会误伤，把好数据也拦掉）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.evidence import assess, tool_names_from_messages  # noqa: E402
from starforge.tools.contract import FAILURE_PREFIX  # noqa: E402


class _Msg:
    def __init__(self, type="ai", name="", content=""):
        self.type = type
        self.name = name
        self.content = content


REPORT_WITH_SOURCES = """# 木星大红斑研究

## 🔍 主要发现
大红斑是反气旋风暴。

## 📚 来源
- NASA 大红斑简介 - https://science.nasa.gov/jupiter/great-red-spot/
- ESA 木星任务 - https://www.esa.int/juice
"""

# REPORT_WITH_SOURCES 里引用的两个 URL。带引用的用例要把它们作为"本轮检索到的"
# 传进 tool_urls —— 否则会被引用核对判成"查不到出处"（见 test_citation_gate.py）。
URL_A = "https://science.nasa.gov/jupiter/great-red-spot/"
URL_B = "https://www.esa.int/juice"

REPORT_NO_SOURCES = """# 木星大红斑研究

## 🔍 主要发现
大红斑是一个巨大的反气旋风暴，风速约 430 km/h。
"""


# ── 环路入口：必须判 False ─────────────────────────────────────────────────

def test_no_tool_no_sources_is_rejected():
    """环路的第一环：研究路由下，没调工具、也没列来源 → 不许沉淀。

    这条如果判 True，整个门控就没有意义了 —— 环路照常转。
    """
    ok, reason = assess(route="research", memory_high=False,
                        tool_names=[], answer=REPORT_NO_SOURCES)
    assert ok is False, f"无证据却通过了: {reason}"
    assert "没有外部依据" in reason


def test_rejected_answer_has_no_urls_to_harvest():
    """确认判 False 不是因为 harvest_sources 抽风，而是报告里真的没有 URL。"""
    from starforge.extraction import harvest_sources
    assert harvest_sources(REPORT_NO_SOURCES) == []


# ── 正常路径不能误伤 ───────────────────────────────────────────────────────

def test_tool_call_passes_even_without_source_list():
    """调过搜索就算有证据 —— 报告没单列来源清单不算失败。

    宁可放过也不能误判：误判会把正常联网的回答拦在记忆库外，
    让系统"看起来什么都没记住"。
    """
    ok, _ = assess(route="research", memory_high=False,
                   tool_names=["search_web"], answer=REPORT_NO_SOURCES)
    assert ok is True


def test_tool_call_plus_matching_sources_passes():
    """调过工具 + 引用能在**本轮检索结果**里对上出处 → 通过。"""
    ok, reason = assess(route="research", memory_high=False,
                        tool_names=["search_web", "fetch_web_page"],
                        tool_urls=[URL_A, URL_B],
                        answer=REPORT_WITH_SOURCES)
    assert ok is True and "来源" in reason


def test_sources_without_tool_call_is_now_blocked():
    """**行为变化（2026-09-12）**：只列来源、没有工具调用记录 → 拦。

    原先这条是放过的，理由是"少见，但列表里有真 URL"。加了引用核对之后
    这个理由不成立：没有工具调用就**没有检索记录可对账**，那些 URL 从哪来无从验证
    —— 而"看起来像真 URL、其实查不到出处"正是要拦的那一种。

    代价是可能误拦一条"其实真去过、只是没记录"的回答。这个代价方向是对的：
    误拦只影响记忆沉淀（用户看到的回答照样输出），误放则会把编造来源写进长期记忆。
    """
    ok, reason = assess(route="research", memory_high=False,
                        tool_names=[], answer=REPORT_WITH_SOURCES)
    assert ok is False
    assert "无从追溯" in reason


def test_non_evidence_tools_do_not_count():
    """不在 EVIDENCE_TOOLS 里的工具不构成证据。

    防的是"调了个无关工具就以为有来源"——比如将来加了计算器/时间工具。
    """
    ok, _ = assess(route="research", memory_high=False,
                   tool_names=["calculator"], answer=REPORT_NO_SOURCES)
    assert ok is False


# ── 记忆版回答：不给工具也要放过 ───────────────────────────────────────────

def test_memory_high_passes_without_tools():
    """高置信命中记忆时走的是无工具的记忆版 agent —— 按定义不可能有工具调用。

    这里判 False 就会把"记忆版回答"永远挡在沉淀之外，而这恰恰是
    research 路由命中记忆时的正常路径。
    """
    ok, reason = assess(route="research", memory_high=True,
                        tool_names=[], answer=REPORT_NO_SOURCES)
    assert ok is True and "记忆" in reason


# ── 路由豁免 ───────────────────────────────────────────────────────────────

def test_teach_and_person_are_not_gated():
    """teach/person 允许讲既有知识和故事，追究外部来源会误判正常行为。"""
    for route in ("teach", "person", "chat"):
        ok, _ = assess(route=route, memory_high=False,
                       tool_names=[], answer=REPORT_NO_SOURCES)
        assert ok is True, f"{route} 不该被门控"


def test_observe_and_data_are_gated():
    """观星/数据路由必须拿外部证据：观星靠 observe_sky 计算，数据靠 NASA 接口。"""
    for route in ("observe", "data"):
        ok, _ = assess(route=route, memory_high=False,
                       tool_names=[], answer=REPORT_NO_SOURCES)
        assert ok is False, f"{route} 应被门控"


def test_observe_tool_counts_as_evidence():
    """observe_sky 是本地确定性计算，不是联网 —— 但它就是观星路由的证据。"""
    ok, _ = assess(route="observe", memory_high=False,
                   tool_names=["observe_sky"], answer=REPORT_NO_SOURCES)
    assert ok is True


def test_unknown_route_is_not_gated():
    """路由读取失败（空串/异常值）时放过，不因为判定逻辑出错而拦数据。"""
    ok, _ = assess(route="", memory_high=False, tool_names=[], answer=REPORT_NO_SOURCES)
    assert ok is True


# ── 工具名提取 ─────────────────────────────────────────────────────────────

def test_tool_names_extracted_deduped_in_order():
    msgs = [
        _Msg("human"), _Msg("ai"),
        _Msg("tool", "search_web"), _Msg("ai"),
        _Msg("tool", "fetch_web_page"), _Msg("ai"),
        _Msg("tool", "search_web"),   # 重复调用：只记一次
    ]
    assert tool_names_from_messages(msgs) == ["search_web", "fetch_web_page"]


def test_ai_tool_calls_are_not_evidence():
    """只看 type=="tool"（真的执行了），不看 AIMessage.tool_calls（只是想调用）。

    tool_calls 可能被 ToolCallLimitMiddleware 拦下 —— 被拦下的调用没有取到
    任何数据，算证据就是自欺。
    """
    class _AIWithCalls:
        type = "ai"
        name = ""
        tool_calls = [{"name": "search_web", "args": {}}]

    assert tool_names_from_messages([_AIWithCalls()]) == []


def test_tool_names_from_messages_is_empty_safe():
    assert tool_names_from_messages([]) == []
    assert tool_names_from_messages(None) == []


# ── 失败的调用不算证据 ─────────────────────────────────────────────────────

def test_failed_tool_is_not_evidence():
    """搜索失败的任务也是"调用过搜索"，但它没取到任何数据。

    不算证据的理由：搜索全挂 + 模型编造 URL 时，若失败仍算证据，门控会放行、
    假来源落库 —— 这恰是门控最该拦住的一种。
    """
    msgs = [_Msg("tool", "search_web", f"{FAILURE_PREFIX}搜索失败：所有搜索 provider 均失败")]
    assert tool_names_from_messages(msgs) == []


def test_successful_tool_still_counts_alongside_failure():
    """一次成功一次失败 → 成功那次仍算证据（不能因为有过失败就全盘否定）。"""
    msgs = [
        _Msg("tool", "search_web", f"{FAILURE_PREFIX}搜索失败：限流"),
        _Msg("tool", "fetch_web_page", "网页正文…（真实内容）"),
    ]
    assert tool_names_from_messages(msgs) == ["fetch_web_page"]


def test_failure_marker_only_matches_at_start():
    """哨兵只在开头算失败 —— 检索结果正文里出现「工具失败」这四个字不算。"""
    assert tool_names_from_messages(
        [_Msg("tool", "search_web", "结果里提到了【工具失败】这个词")]) == ["search_web"]


def test_all_searches_failed_and_no_sources_is_rejected():
    """端到端：搜索全挂、报告也没列出任何来源 → 门控判否。"""
    msgs = [_Msg("tool", "search_web", f"{FAILURE_PREFIX}搜索失败：超时")]
    ok, _ = assess(route="research", memory_high=False,
                   tool_names=tool_names_from_messages(msgs),
                   answer=REPORT_NO_SOURCES)
    assert ok is False
