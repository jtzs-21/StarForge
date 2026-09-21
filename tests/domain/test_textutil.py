"""starforge.core.textutil 的测试：容错 JSON 解析 + 来源抽取。

`extract_json` 部分：推理模型输出的 JSON 可能带 markdown 围栏、尾部杂文、字符串内字面
换行/制表符、reason 里孤立花括号等。这些旧实现全崩，修好后必须用测试锁住，且判分器与
生产决策节点共用同一份实现。

`harvest_sources` 部分：两个消费方是 `multiagent._write_items`（写主题来源）和
`eval/judge.py`（判回答有无出处）。
"""

from starforge.core.textutil import extract_json, harvest_sources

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

# ── 记忆沉淀的行级前置过滤 ────────────────────────────────────────────────
# 消费方是 `sources/memory.save_research`（唯一写向量库的咽喉）。
# 这一层是**不可逆**的：被它删掉的内容，后续任何一层都再看不到。

from starforge.core.textutil import prefilter_for_memory   # noqa: E402

def test_prefilter_drops_observation_parameters():
    """纯观测参数行整行删掉 —— 这是它存在的理由（"今晚木星几点"不该进长期记忆）。"""
    text, dropped = prefilter_for_memory(
        "- 目标：木星（Jupiter）\n"
        "- 高度角：52°，方位角：168°（南偏东）\n"
        "- 当晚月相：亏凸月，照明度 78%\n"
        "面朝南偏东抬头约一半天高就能看到。")
    assert "高度角" not in text and "照明度" not in text
    assert "面朝南偏东抬头约一半天高就能看到。" in text, "通俗解读被连坐删掉了"
    assert dropped == 2

def test_prefilter_keeps_historical_dates():
    """**回归闸**：日期本身不是时效标记，不许按日期删行。

    曾经的实现把 `\\d{4}年\\d{1,2}月\\d{1,2}日` 列进时效正则，于是萨根这行被整行
    删掉 —— 丢的是出生日期**和出生地**，人物传记里最耐久的常识，而且不可逆。
    mem0 官方的 memory-triage 也是这个立场：时间戳应当用来**锚定**事实，不是删除信号。
    """
    text, dropped = prefilter_for_memory(
        "卡尔·爱德华·萨根 1934 年 11 月 9 日出生于纽约布鲁克林的一个犹太移民家庭。")
    assert "布鲁克林" in text and "1934" in text, f"历史日期行被误杀了: {text!r}"
    assert dropped == 0

def test_prefilter_drops_narration():
    """工具执行叙述写的是"我做了什么"，不是"世界是什么"。"""
    text, dropped = prefilter_for_memory(
        "根据搜索结果，木星有 95 颗已确认卫星。\n木星的大红斑是反气旋风暴。")
    assert "根据搜索结果" not in text
    assert "大红斑是反气旋风暴" in text
    assert dropped == 1

def test_prefilter_is_a_byte_level_no_op_when_nothing_matches():
    """**回归闸**：没有任何时效/叙述命中时，输出必须与输入**逐字相同**。

    句子切分后用 `\\n` 重排会**静默改变**喂给 mem0 的文本，即使一个字都没删。
    实测代价：两条 fixture 的 `cap_ok` 从 1.000 / 0.667 掉到 0.000（存进去的条数变多、
    越过上限），而它们一条时效都没命中 —— 副作用落在了"本该零影响"的输入上。
    过滤器该做的只有"删"，不该顺带重排正文。这也正是"短输入零回归"的根据：
    `tests/memory/test_memory_sources.py` 用的就是下面这种短输入。
    """
    for src in ("木星大红斑是一次持续数百年的巨型反气旋风暴，风速超过 400 公里每小时。",
                "- 大红斑是反气旋风暴\n- 风速约 432 km/h",
                "# 木星观测指南\n\n## 📚 来源\n- Skyfield 星历计算\n\n木星自转约 10 小时一圈。"):
        text, dropped = prefilter_for_memory(src)
        assert text == src, f"没有命中却改动了正文: {src!r} -> {text!r}"
        assert dropped == 0

def test_prefilter_strips_scaffold_and_bullets_alongside_a_drop():
    """确实删掉内容时，顺带清掉 Markdown 脚手架与项目符号（它们不算删除）。"""
    text, dropped = prefilter_for_memory(
        "# 木星观测指南\n- 高度角：52°\n- 木星自转约 10 小时一圈。")
    assert "#" not in text and "高度角" not in text
    assert text == "木星自转约 10 小时一圈。"
    assert dropped == 1

def test_prefilter_keeps_durable_part_of_one_long_line():
    """**回归闸**：压缩 agent 常把整份摘要输出成**一行长文本**，行内混着 durable 与时效。

    行粒度下，行里只要有一个时效词就把整行（含全部 durable）删光 —— 实测后果是
    `save_research` 一条都写不出，那一轮的长期记忆**全部丢失**，比"漏一条时效"严重得多
    （`composite-observe-and-teach` 有一条 run 就是这么变成 `nothing_stored` 的）。
    句子才是一条独立成立的陈述，才是"明天再看还对不对"真正的作用对象。
    """
    text, dropped = prefilter_for_memory(
        "木星是太阳系最大行星，自转约10小时一圈；今晚 22:47 木星中天，高度角 52°；"
        "大红斑是持续数百年的巨型反气旋风暴。")
    assert "太阳系最大行星" in text, f"durable 被连坐删了: {text!r}"
    assert "大红斑" in text, f"durable 被连坐删了: {text!r}"
    assert "22:47" not in text and "高度角" not in text
    assert dropped == 1

def test_prefilter_known_loss_when_knowledge_shares_a_line_with_time():
    """**已知损失，锁住它免得被误以为没发生**：知识与时效同处一行时，整行删会连知识
    一起丢（`当晚 23:30 前后木卫一会投下影子` 里的木卫一凌日知识）。

    行级过滤的取舍就是这样：整段丢会误杀观测指南里的"伽利略卫星/红光手电"
    （见 eval/datasets/memquality/observe_guide.yaml），行级丢只损失混装行。
    """
    text, _ = prefilter_for_memory("当晚 23:30 前后木卫一会投下影子。")
    assert text == "", "混装行现在是被整行删掉的 —— 若这里变了，同步更新这条断言"
