"""引用核对（全部离线，无 LLM、不触网）。

**这是证据门控剩下的那个洞的补丁**：原先门控只判断"有没有成功调过工具"和
"回答里有没有 URL"。于是**一个凭空写出来、格式合法的 URL，只要这一轮调用过
任意数据工具，就能拿到 evidence_ok=True 并沉淀进长期记忆库** —— 然后触发
"假来源落库 → 下次命中记忆 → 不再联网"那个自我强化环。

做法照抄两个独立参考实现（本轮调研）：
- deer-flow `receipt_verification.py`：把报告里的引用逐条对回工具执行流水；
- Astro_Agent `bibkey_allowlist` / StarWhisper `missing_citations`：集合差集。
三者都是**纯确定性匹配**，都不上 embedding、不上 LLM。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.citations import (  # noqa: E402
    extract_urls, has_source_section, normalize_url, verify,
)

REAL = "https://science.nasa.gov/jupiter/great-red-spot/"
FAKE = "https://nature.com/articles/fabricated-2026"


def _answer(urls, with_section=True):
    body = "# 木星大红斑研究\n\n大红斑是反气旋风暴。\n"
    if with_section:
        body += "\n## 📚 来源\n" + "\n".join(f"- 资料 {i+1} - {u}" for i, u in enumerate(urls))
    return body


# ── URL 归一化：只做不改变指向的归一化 ────────────────────────────────────

def test_normalize_drops_www_slash_fragment_and_tracking():
    a = normalize_url("https://WWW.NASA.gov/x/?utm_source=tw#sec")
    b = normalize_url("https://nasa.gov/x")
    assert a == b, f"{a} != {b}"


def test_normalize_keeps_meaningful_query():
    """非跟踪参数可能改变内容，不能丢。"""
    a = normalize_url("https://example.com/search?q=mars")
    b = normalize_url("https://example.com/search")
    assert a != b


def test_normalize_strips_chinese_trailing_punctuation():
    """中文行文里 "见 https://a.com/x。" 是常态 —— 不剥句号会永远对不上。"""
    assert normalize_url("https://a.com/x。") == "https://a.com/x"
    assert normalize_url("https://a.com/x）") == "https://a.com/x"
    assert normalize_url("https://a.com/x，") == "https://a.com/x"


def test_extract_urls_dedupes_and_orders():
    text = "见 https://a.com/x 和 https://b.com/y，还有 https://a.com/x。"
    assert extract_urls(text) == ["https://a.com/x", "https://b.com/y"]


# ── 来源小节识别 ──────────────────────────────────────────────────────────

def test_source_section_detected():
    assert has_source_section(_answer([REAL])) is True
    assert has_source_section("## References\n- x") is True
    assert has_source_section("# 标题\n\n正文里提到 https://a.com") is False


# ── 核对本身 ──────────────────────────────────────────────────────────────

def test_citation_with_source_is_resolved():
    v = verify(_answer([REAL]), [REAL])
    assert v.resolved == (normalize_url(REAL),)
    assert v.unverified == ()
    assert v.fabricated_claim is False


def test_invented_citation_is_unverified():
    """核心用例：报告里列了一个本轮没检索到的 URL。"""
    v = verify(_answer([REAL, FAKE]), [REAL])
    assert v.unverified == (normalize_url(FAKE),)
    assert v.fabricated_claim is True


def test_url_variants_still_match():
    """同一篇文章带不带 www / 尾斜杠 / utm 是同一个来源，不能误报。"""
    v = verify(_answer(["https://www.science.nasa.gov/jupiter/great-red-spot"]),
               ["https://science.nasa.gov/jupiter/great-red-spot/?utm_source=news"])
    assert v.fabricated_claim is False, v.unverified


def test_no_source_section_means_no_fabrication_claim():
    """正文里提到一个站点（比如 https://apod.nasa.gov）不算"主张有来源"。

    只在回答**明确列出来源**时才追究 —— 否则会把正常提及当成编造。
    """
    answer = "# 标题\n\n你可以在 https://apod.nasa.gov 看到每日天文图。\n"
    v = verify(answer, [])
    assert v.cited == (normalize_url("https://apod.nasa.gov"),)
    assert v.fabricated_claim is False


def test_source_section_with_zero_citations_is_not_fabrication():
    """列了来源小节但一条 URL 都没有 → 不是"编造"，是"没有来源"（另一条判定管）。"""
    v = verify("## 来源\n- 长期记忆\n", [])
    assert v.cited == () and v.fabricated_claim is False


def test_summary_states_its_limitation():
    """结论必须带上边界：能对上出处 ≠ 内容正确。"""
    v = verify(_answer([REAL, FAKE]), [REAL])
    s = v.summary()
    assert "不校验内容是否正确" in s


def test_wide_pool_avoids_false_accusation():
    """检索池宁宽勿窄：抓取正文里出现的链接也算本轮检索到的。"""
    v = verify(_answer([FAKE]), [REAL, FAKE, "https://other.com/x"])
    assert v.fabricated_claim is False
