"""starforge.textutil 的测试：容错 JSON 解析 + 来源抽取。

`extract_json` 部分：推理模型输出的 JSON 可能带 markdown 围栏、尾部杂文、
字符串内字面换行/制表符、reason 里孤立花括号等。这些旧实现全崩，修好后必须
用测试锁住。**它原先挂在 `eval/judgemodel` 上**：那时只有评分器用健壮实现，
生产侧另有一份"只剥围栏"的脆弱版本。2026-09-12 盘点时两处合并到 `textutil`，
测试随之搬家 —— 判分器与生产决策节点用的是**同一份**。

`harvest_sources` 部分：2026-09-12 从已删除的 `starforge.extraction` 搬过来。
它的两个消费方（`multiagent._write_items` 写主题来源、`eval/judge.py` 判回答
有无出处）都还在，所以测试跟着搬。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge.textutil import extract_json, harvest_sources  # noqa: E402

REPORT = """# 新疆观银河观测指南
> 新疆是全国顶级观星地之一

## 🔍 主要发现
- 银河呈淡雾状乳白色带

## 📚 来源
- NASA Solar System - https://science.nasa.gov/solar-system/
- ESA Science - https://www.esa.int/Science_Exploration/Space_Science
"""


def test_clean_json():
    """最常见的正常情形：content 就是干净 JSON。"""
    assert extract_json('{"a": 1}') == {"a": 1}


def test_markdown_fence():
    """模型用 ```json ... ``` 包裹。"""
    assert extract_json('```json\n{"faithfulness": 10}\n```') == {"faithfulness": 10}


def test_trailing_prose():
    """JSON 后面跟"谢谢"等杂文。旧实现靠从末尾 { 截，会截到杂文失败。"""
    out = extract_json('{"pass": true} 谢谢回答 😊')
    assert out == {"pass": True}


def test_reason_with_braces():
    """reason 里含孤立 { ，但外层 JSON 是完整对象，应提取出正式 JSON。"""
    text = '{"comment": "a { lone brace"}\n补充：blah'
    assert extract_json(text)["comment"] == "a { lone brace"


def test_literal_newline_in_string():
    """字符串内用真实换行而非 \n 转义（LLM 高频犯错），strict=False 应容忍。"""
    text = '{"reason": "第一行\n第二行"}'
    assert extract_json(text)["reason"] == "第一行\n第二行"


def test_empty_and_garbage():
    """空串无 JSON → None。"""
    assert extract_json("") is None
    assert extract_json("没有任何 JSON 的纯文字") is None


def test_nested_json_block_picks_outer():
    """多个花括号块时取完整对象，而不是被字符串里的花括号误导。"""
    text = '{"faithfulness": {"score": 8, "reason": "ok"}}'
    assert extract_json(text)["faithfulness"]["score"] == 8


# ── 来源抽取（确定性，修 metadata.sources 永远为空） ──────────────────────

def test_harvest_sources_from_section():
    urls = harvest_sources(REPORT)
    assert "https://science.nasa.gov/solar-system/" in urls
    assert "https://www.esa.int/Science_Exploration/Space_Science" in urls
    assert len(urls) == 2, urls


def test_harvest_sources_dedupes():
    doc = "## 📚 来源\n- A - https://a.com/x\n- B - https://a.com/x\n"
    assert harvest_sources(doc) == ["https://a.com/x"]


def test_harvest_sources_stops_at_next_heading():
    doc = ("## 📚 来源\n- A - https://a.com\n\n## 附录\n- https://b.com\n")
    assert harvest_sources(doc) == ["https://a.com"]


def test_harvest_sources_falls_back_to_whole_doc():
    assert harvest_sources("见 https://c.com/page 的说明") == ["https://c.com/page"]


def test_harvest_sources_no_urls():
    assert harvest_sources("这里没有链接") == []
