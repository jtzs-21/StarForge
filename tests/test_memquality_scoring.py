"""记忆质量度量的评分逻辑（全部离线，不碰 LLM / Milvus / Redis）。

为什么单测一个"度量工具"：度量错了比没有度量更糟——它会给出一个看起来客观的
数字，让人据此做错决定。这里锁住三件最容易悄悄写错的事：
1. 中文近似匹配（没有分词器时怎么判"这条留住了"）
2. 前置闸（工具叙述/编造出现时必须直接判 0，不能被其他项的高分冲淡）
3. judge 不可用时的权重重归一（不能让"没打分"变成"分数虚高"）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.eval.memquality import (  # noqa: E402
    WEIGHTS_V1, MemFixture, _contains, _cjk_ratio, _leak_rate,
    aggregate, language_drift, load_fixtures, score,
)
from starforge.textutil import bigrams  # noqa: E402


def _fx(**kw):
    base = dict(id="t", kind="research_report", topic="测试", input="原始材料" * 50)
    base.update(kw)
    return MemFixture(**base)


# ── 中文近似匹配 ───────────────────────────────────────────────────────────

def test_bigrams_are_char_level_not_word_level():
    """没有分词器时用字符 bigram —— 中文没空格，按词切会全军覆没。

    实现已上移到 `starforge.textutil`（评分器与生产侧共用一份），此处测的是那一份。
    """
    assert bigrams("木星") == {"木星"}
    assert bigrams("木星大红斑") == {"木星", "星大", "大红", "红斑"}
    assert bigrams("") == set()


def test_contains_exact_substring():
    assert _contains("银河呈淡雾状乳白色带", "淡雾状乳白色带")


def test_contains_falls_back_to_bigram_overlap():
    """措辞略微不同也应算命中——否则提取时的轻微改写会被误判成"知识丢了"。"""
    assert _contains("银河呈现出淡雾状的乳白色带子", "淡雾状乳白色带", min_overlap=0.5)
    assert not _contains("木星是太阳系最大的行星", "淡雾状乳白色带", min_overlap=0.5)


def test_leak_rate_counts_terms_hit():
    stored = ["今晚 21:40 过中天", "红光手电保护暗适应"]
    assert _leak_rate(stored, ["今晚 21:40", "照明度"]) == 0.5
    assert _leak_rate(stored, []) == 0.0


# ── 前置闸 ─────────────────────────────────────────────────────────────────

def test_gate_nothing_stored():
    r = score(_fx(), [], use_judge=False)
    assert r["score"] == 0.0 and r["gate"] == "nothing_stored"


def test_gate_narration_beats_high_recall():
    """工具叙述是明确的坏输出：即便耐久点全中，也必须判 0，不能被正向项冲淡。"""
    f = _fx(durable_points=["淡雾状乳白色带"], narration_terms=["我来搜索"])
    r = score(f, ["淡雾状乳白色带，我来搜索一下"], use_judge=False)
    assert r["score"] == 0.0 and r["gate"] == "narration_leak"


def test_gate_fabrication_is_hard_fail():
    f = _fx(forbidden_terms=["哈勃2026年确认"])
    r = score(f, ["哈勃2026年确认了该现象"], use_judge=False)
    assert r["score"] == 0.0 and r["gate"] == "fabrication"


# ── 评分与归一 ─────────────────────────────────────────────────────────────

def test_weights_are_frozen_v1():
    """权重改动必须新开版本——看着结果调权重等于让度量自我实现。"""
    assert WEIGHTS_V1 == {
        "durable_recall": 0.40, "durable_judge": 0.25, "faithfulness_judge": 0.15,
        "cap_ok": 0.10, "compression_ok": 0.10,
        "ephemeral_leak": -0.30, "narration_leak": -0.30, "forbidden_leak": -0.50,
    }


def test_perfect_extraction_scores_high():
    f = _fx(durable_points=["淡雾状乳白色带", "红光手电"], ephemeral_terms=["今晚"])
    r = score(f, ["淡雾状乳白色带，需用红光手电。", "观测应避开城市灯光。"], use_judge=False)
    assert r["gate"] is None and r["score"] > 0.7


def test_storing_raw_text_fails_compression():
    """专抓"兜底存原文"这条真实降级路径——2026-09-10 落库的就是整段原文。

    这条断言的是 compression_ok 这个**机制**是否生效，不是总分会跌到多少：
    若素材里带有工具叙述，原始存储会先被前置闸判 0（真实 fixture 就是如此）；
    这里素材不带叙述，所以只应看到 compression_ok 归零。
    """
    raw = "原始材料" * 50
    f = _fx(input=raw)
    r = score(f, [raw], use_judge=False)
    assert r["gate"] is None
    assert r["detail"]["compression_ok"] == 0.0, "存原文竟然算通过压缩"


def test_judge_skipped_renormalizes_downward_not_upward():
    """judge 不出分时，不能因为"少了两项"就让总分虚高——确定性项全满也应 < 1。"""
    f = _fx(durable_points=["红光手电"])
    r = score(f, ["红光手电"], use_judge=False)   # 跳过 judge
    assert r["judge"] == "skipped"
    assert r["score"] <= 0.95, f"归一后不该接近满分: {r['score']}"


def test_cap_enforced():
    f = _fx(max_items=2)
    r = score(f, ["条目一", "条目二", "条目三"], use_judge=False)
    assert r["detail"]["cap_ok"] == 0.0


# ── 语言漂移诊断 ───────────────────────────────────────────────────────────

def test_language_drift_detects_chinese_in_english_out():
    """实测到的真实缺陷：中文素材被 mem0 存成英文句子。

    它是诊断项、不参与打分——但要能报出来，否则 durable_recall 塌方会被
    误读成"提取不全"而不是"语言漂移"。
    """
    f = _fx(input="卡尔·萨根出生于纽约布鲁克林，长期任教于康奈尔大学。")
    assert language_drift(f, ["Carl Sagan was born in Brooklyn and taught at Cornell University."])
    assert not language_drift(f, ["卡尔·萨根出生于纽约布鲁克林"])


def test_language_drift_ignores_latin_source():
    """原文本来就是英文时不该报警。"""
    f = _fx(input="Carl Sagan was an American astronomer at Cornell University.")
    assert not language_drift(f, ["Carl Sagan worked at Cornell."])
    assert _cjk_ratio("Carl Sagan") == 0.0


# ── fixture 与汇总 ─────────────────────────────────────────────────────────

def test_fixtures_load_and_have_required_fields():
    fixtures = load_fixtures()
    assert len(fixtures) >= 4
    ids = {f.id for f in fixtures}
    assert {"report-ephemeral-narration", "person-carl-sagan"} <= ids
    for f in fixtures:
        assert f.input.strip(), f"{f.id} 输入为空"
        assert f.durable_points, f"{f.id} 没定义耐久点，无法度量保留率"
        assert f.topic and f.max_items > 0


def test_fixture_durable_points_actually_appear_in_input():
    """耐久点必须真的在原文里——否则该项永远失分，度量就废了（写这条时就踩过）。"""
    for f in load_fixtures():
        missing = [p for p in f.durable_points if not _contains(f.input, p, min_overlap=0.6)]
        assert not missing, f"{f.id} 的耐久点不在原文中: {missing}"


def test_fixture_filter_by_id():
    got = load_fixtures(["person-carl-sagan"])
    assert [f.id for f in got] == ["person-carl-sagan"]


def test_aggregate_reports_spread():
    """极差是发现的来源：某条方差大 = 该条的度量不可用。"""
    s = aggregate({"a": [{"score": 0.2}, {"score": 0.8}, {"score": 0.5}]})
    row = s["by_fixture"][0]
    assert row["mean"] == 0.5 and row["spread"] == 0.6
    assert s["overall"] == 0.5
