"""记忆提炼的规则层与质量过滤（全部离线，不调 LLM）。

为什么要重点测规则层：它是**离线兜底路径**，也是 LLM 之外唯一能拦住
"时效数据 + 工具叙述"的防线。2026-09-10 的事故正是这两类内容进了记忆库
（"月照97%"、"规划工具无坐标"），所以这里逐条锁住它们。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import starforge.extraction as E  # noqa: E402

REPORT = """# 新疆观银河观测指南
> 新疆是全国顶级观星地之一

## 🔍 主要发现
- 银河呈淡雾状乳白色带，并非清晰亮线，用双筒望远镜可看到其中的星团与暗尘带
- 银心位于偏南低空（约 15-20°），需选择朝南、开阔无遮挡的位置
- 2026年9月10日月照 97%（近满月），严重不利于拍摄银河
- 今晚 21:40 银心过中天，观测高度角 43°

我来搜索一下最新数据……根据搜索结果，风速约 430 km/h。

## 📚 来源
- NASA Solar System - https://science.nasa.gov/solar-system/
- ESA Science - https://www.esa.int/Science_Exploration/Space_Science
"""


# ── 规则前置过滤 ───────────────────────────────────────────────────────────

def test_prefilter_drops_ephemeral_lines():
    """时效行必须掉——它们过了当天就是错的。"""
    out = E._prefilter(REPORT)
    assert "月照 97%" not in out
    assert "今晚 21:40" not in out
    assert "高度角" not in out


def test_prefilter_drops_narration_lines():
    """工具执行叙述必须掉——写的是"我做了什么"，不是知识。"""
    out = E._prefilter(REPORT)
    assert "我来搜索" not in out
    assert "根据搜索结果" not in out


def test_prefilter_drops_markdown_scaffolding_keeps_bullets():
    out = E._prefilter(REPORT)
    assert not out.startswith("#")          # 标题没了
    assert ">" not in out.split("\n")[0]    # 引用行没了
    assert "淡雾状乳白色带" in out           # 正文留着
    assert "夏威夷" not in out               # 原文没有的不该凭空出现


def test_prefilter_strips_bullet_markers():
    out = E._prefilter("- 银心位于偏南低空")
    assert out == "银心位于偏南低空", out


def test_prefilter_empty_input():
    assert E._prefilter("") == ""


# ── 来源抽取（确定性，修 metadata.sources 永远为空） ────────────────────────

def test_harvest_sources_from_section():
    urls = E.harvest_sources(REPORT)
    assert "https://science.nasa.gov/solar-system/" in urls
    assert "https://www.esa.int/Science_Exploration/Space_Science" in urls
    assert len(urls) == 2, urls


def test_harvest_sources_dedupes():
    doc = "## 📚 来源\n- A - https://a.com/x\n- B - https://a.com/x\n"
    assert E.harvest_sources(doc) == ["https://a.com/x"]


def test_harvest_sources_stops_at_next_heading():
    doc = ("## 📚 来源\n- A - https://a.com\n\n## 附录\n- https://b.com\n")
    assert E.harvest_sources(doc) == ["https://a.com"]


def test_harvest_sources_falls_back_to_whole_doc():
    assert E.harvest_sources("见 https://c.com/page 的说明") == ["https://c.com/page"]


def test_harvest_sources_no_urls():
    assert E.harvest_sources("这里没有链接") == []


# ── 质量过滤：防编造是核心 ─────────────────────────────────────────────────

def test_quality_filter_drops_item_without_quote():
    cleaned = "银河呈淡雾状乳白色带，用双筒望远镜可见星团。"
    items = [{"text": "银河是乳白色的", "quote": ""}]
    assert E._quality_filter(items, cleaned) == []


def test_quality_filter_drops_fabricated_quote():
    """quote 在原文里找不到依据 = 模型编了一句支撑——直接丢，这是最便宜的幻觉闸。"""
    cleaned = "银河呈淡雾状乳白色带。"
    items = [{"text": "哈勃2026年确认了银河结构", "quote": "哈勃2026年确认了银河结构"}]
    assert E._quality_filter(items, cleaned) == []


def test_grounded_tolerates_whitespace_difference():
    """中文里"约 20 分钟"与"约20分钟"的差别不该判成编造。

    实测事故：只用精确子串时，这类空格/标点差异导致**几乎所有好条目被丢弃**，
    度量里 4 条只剩 1 条入账、知识大量丢失，总分掉了 0.128。
    """
    cleaned = "观测前让眼睛适应黑暗约 20 分钟，要用也请用红光手电。"
    assert E._grounded("观测前让眼睛适应黑暗约20分钟", cleaned)
    items = [{"text": "观测前让眼睛适应黑暗约20分钟，宜用红光手电",
              "quote": "观测前让眼睛适应黑暗约20分钟"}]
    assert len(E._quality_filter(items, cleaned)) == 1


def test_grounded_tolerates_punctuation_difference():
    cleaned = "木星的四大伽利略卫星用双筒望远镜即可分辨，手持观察时抖动比口径更影响效果。"
    assert E._grounded("手持观察时抖动比口径更影响效果", cleaned)   # 原文是「，」此处无标点


def test_grounded_rejects_unrelated_sentence():
    """放宽后底线不能松：凭空生成的句子仍须被拒。"""
    cleaned = "银河呈淡雾状乳白色带，用双筒望远镜可见星团。"
    assert not E._grounded("哈勃望远镜2026年确认了银河的旋臂结构", cleaned)
    assert not E._grounded("", cleaned)


def test_grounded_allows_light_rephrasing():
    """允许轻微改写（模型换个说法），但要求几乎每个字都能对上。"""
    cleaned = "萨根提出金星表面极端温室效应假说，解释金星表面约 460°C 的高温。"
    assert E._grounded("金星表面极端温室效应假说", cleaned)


def test_quality_filter_keeps_grounded_item():
    cleaned = "银河呈淡雾状乳白色带，用双筒望远镜可见星团。"
    items = [{"text": "银河呈淡雾状乳白色带，用双筒望远镜可见星团",
              "quote": "银河呈淡雾状乳白色带"}]
    got = E._quality_filter(items, cleaned)
    assert len(got) == 1 and got[0]["kind"] == "knowledge"


def test_quality_filter_drops_too_long_and_too_short():
    cleaned = "短。银河呈淡雾状乳白色带，用双筒望远镜可见其中的星团与暗尘带。"
    long_text = "银河" * 200
    items = [{"text": "太短", "quote": "短"},
             {"text": long_text, "quote": "银河呈淡雾状乳白色带"}]
    assert E._quality_filter(items, cleaned) == []


def test_quality_filter_drops_second_net_ephemeral():
    """过了 prefilter 又被 LLM 生成的时效内容，二次网也要拦住。"""
    cleaned = "今晚 21:40 过中天。银河呈淡雾状乳白色带，用双筒望远镜可见。"
    items = [{"text": "今晚 21:40 观测最佳", "quote": "今晚 21:40 过中天"}]
    assert E._quality_filter(items, cleaned) == []


def test_quality_filter_drops_dangling_pronoun():
    cleaned = "它是太阳系最大的行星。木星大红斑是反气旋风暴，已经持续数百年。"
    items = [{"text": "它已经持续了数百年", "quote": "它是太阳系最大的行星"}]
    assert E._quality_filter(items, cleaned) == []


def _many_items(n: int) -> tuple[list[dict], str]:
    """造 n 条互不相似、quote 可验证的条目。"""
    tags = ["木星大红斑", "黑洞视界", "潮汐锁定", "蟹状星云", "猎户座大星云",
            "哈勃常数", "引力透镜", "白矮星", "中子星", "红巨星"][:n]
    texts = [f"{t}是值得长期记住的天文概念" for t in tags]
    return ([{"text": t, "kind": "knowledge", "quote": t} for t in texts], "\n".join(texts))


def test_quality_filter_caps_items():
    items, cleaned = _many_items(10)
    assert len(E._quality_filter(items, cleaned)) == E.MAX_ITEMS


def test_quality_filter_drops_near_duplicates():
    """阈值 0.8 只抓"几乎逐字相同"（差标点/个别字）。

    说清楚它的实际射程：措辞改写的重复（如"银心约15-20°"/"银心约15-17°"）
    Jaccard 只有 0.3~0.6，**这个网抓不到**。它是一层便宜的保险，不是去重方案。
    """
    a = "木星大红斑是反气旋风暴，已经持续数百年"
    b = "木星大红斑是反气旋风暴已经持续数百年"      # 只少一个逗号
    assert E._near_duplicate(a, b), "差一个标点就该判重"
    cleaned = a + "。" + b + "。"
    items = [{"text": a, "quote": a}, {"text": b, "quote": b}]
    assert len(E._quality_filter(items, cleaned)) == 1


def test_near_duplicate_threshold_reach_is_limited():
    """记录阈值的边界：改写型重复抓不到——避免误以为这层能解决去重。"""
    a = "银心位于偏南低空约 15-20 度，需选择朝南开阔无遮挡的位置"
    b = "银心高度角约 15-17 度，观测需朝南且避开遮挡"
    assert not E._near_duplicate(a, b)


# ── 端到端（LLM 被打桩，测接线与兜底） ─────────────────────────────────────

def test_extract_returns_empty_for_ephemeral_only(monkeypatch):
    """纯时效内容应判定"无可沉淀"——不写记忆是正确结果，不是失败。"""
    monkeypatch.setattr(E, "_llm_extract", lambda c: [])
    only_ephemeral = "今晚 21:40 木星过中天，高度角 43°，照明度 97%。" * 6
    assert E.extract_memories(only_ephemeral, "观星") == []


def test_extract_falls_back_to_rules_when_llm_fails(monkeypatch):
    """LLM 挂掉时，规则兜底仍应产出条目——离线可用是硬要求。"""
    def boom(_):
        raise RuntimeError("模型不可用")
    monkeypatch.setattr(E, "_llm_extract", boom)
    got = E.extract_memories(REPORT, "新疆观星")
    assert got, "规则兜底没产出任何条目"
    assert all(i["quote"] == i["text"] for i in got)   # 兜底条目就是原文切片，不可能编造


def test_extract_uses_llm_items_when_valid(monkeypatch):
    monkeypatch.setattr(E, "_llm_extract", lambda c: [
        {"text": "银河呈淡雾状乳白色带", "kind": "knowledge", "quote": "银河呈淡雾状乳白色带"},
    ])
    got = E.extract_memories(REPORT, "新疆观星")
    assert got and got[0]["text"] == "银河呈淡雾状乳白色带"


def test_extract_empty_input():
    assert E.extract_memories("", "x") == []
    assert E.extract_memories("   \n  ", "x") == []
