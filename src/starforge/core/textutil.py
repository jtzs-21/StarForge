"""生产与评测**共用**的文本小工具。

**为什么单独成一个模块**：下面这几段逻辑同时被「生产侧」（`starforge.orchestration.multiagent`
各决策节点、`starforge.sources.memory` 写记忆）与「评测侧」（`starforge.eval.*` 打分）
依赖。放在任意一侧都逼对方跨层 import；而两边各写一份（2026-09-12 盘点时的实况：
`extract_json` 有 3 处、字符 bigram 有 2 对）会**静默分叉** ——
最要命的一处是评分器与被测对象用的不是同一套相似度，
指标就不再测它声称测的东西，而且**不会红**。

`harvest_sources` 是 2026-09-12 从 `starforge.extraction` 搬进来的：那个模块
（自建提炼）已随换回 mem0 一并删除，但来源抽取与提炼无关，两处消费方
（`multiagent._write_items` 写主题来源、`eval/judge.py` 判回答有无出处）都还在。

`prefilter_for_memory` 走的是同一条路：自建提炼器没了，但它那道**规则前置闸**治的是
另一个仍在的问题（时效内容混进长期记忆），且与"用不用 mem0 提炼"无关。
"""

import json
import re

# 从「## 📚 来源」小节抓 URL。`_SOURCE_HEAD_RE` 认那段小节的标题行。
_URL_RE = re.compile(r"https?://[^\s)\]>，。；、\"']+")
_SOURCE_HEAD_RE = re.compile(r"^\s*#{1,6}\s*📚?\s*来源")

# ── 记忆沉淀的行级前置过滤 ────────────────────────────────────────────────
# 工具执行叙述：写的是"我做了什么"，不是"世界是什么"
_NARRATION_RE = re.compile(
    r"我来|让我|正在|已搜索|根据搜索结果|调用工具|下一步|获取到|抓取|打开网页|搜索一下|我来查"
)
# 时效数据：**只认「当下此刻」的明确标记**，不认日期本身。
#
# 为什么**不**把 `\d{4}年\d{1,2}月\d{1,2}日` 算进来：一个日期本身不表示时效。
# 它在「萨根 1934 年 11 月 9 日出生于布鲁克林」里是永久事实，在「2026年9月10日月照97%」
# 里才是时效。整行删掉前者，丢的是人物传记最耐久的常识 —— 实测过，真发生了。
# mem0 官方的 memory-triage 也是这个立场：时间戳"永远不该单独成条，但**应当用来锚定
# 其他事实**"，时效事实的正确处理是加锚（`As of YYYY-MM-DD, …`）而不是删除。
# 所以日期行留给写入侧的提示词原则去判，这一层不碰。
#
# **已知漏网**（接受，因为漏网可挽回、误杀不可逆）：认不出"木星为黎明前升起天体"
# "当日值日星宿为心宿"这类**语义**时效 —— 真值锚在某一天，句子里却没有日期标记。
# 那类只能靠写入侧的提示词原则兜。"durable fact vs passing state"是语义判断，
# 正则原理上做不了。
# **已知误伤**：历史叙述里的"当晚"（"伽利略于 1610 年 1 月 7 日晚观测到…"）会被整行删掉。
_EPHEMERAL_RE = re.compile(
    r"今晚|今夜|明晚|今晨|本周|本月|今日|当天|当日"
    r"|\d{1,2}\s*[:：]\s*\d{2}"
    r"|照明度|月相|月照|满月|高度角|方位角|视直径|中天时间|最佳观赏时间"
)
# Markdown 脚手架：结构标记本身不是知识
_SCAFFOLD_RE = re.compile(r"^\s*(#{1,6}\s|>\s|\||```|~~~|---\s*$|\*\*\*\s*$)")

BULLET_RE = re.compile(r"^\s*[-*+•]\s*|^\s*\d+[.、)]\s*")
# 句子边界：中文句读 + 换行由调用方按行处理。零宽断言，保留标点。
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；!?;])")

# 过滤后少于这么多字、**且确实删掉过实质行** → 判定"这一段本来就是一次性的"，不写库。
#
# **只留「几乎为空」这一档，不设"太短就不值得存"的档。** 曾取 80（约两三句完整话），
# 实测它把真耐久内容一起丢了：`木星是太阳系最大行星。今晚 04:51 木星中天，高度角 21°。
# 大红斑是反气旋风暴。` 删掉时效句后剩 22 字的**真知识**，被那道闸一并丢掉。
#
# 取 5 是照 mem0 官方进阶课给的 `is_meaningful()` 示例（`if len(content) < 5: return False`），
# 不是自己拍的数字。再低就没有意义（只剩标点/单字）。
#
# 为什么宁可留着碎片也不愿设高阈值：**错误代价不对称**。漏掉一句时效是"延迟绑定、
# 可逆"；误杀一段真知识是"破坏原始信号、不可逆"。所以阈值只用来挡"过滤完什么都不剩"。
MIN_KEEP_CHARS = 5


def prefilter_for_memory(content: str) -> tuple[str, int]:
    """过滤掉时效/工具叙述内容，返回 `(剩余正文, 删掉的陈述数)`。

    一步删一个**陈述**（句 / 行）：命中时效数据或工具执行叙述就整句删掉。
    另去掉 Markdown 脚手架（含来源小节的标题行）与项目符号 —— 那些只是排版，
    **不计入 `dropped`**。来源小节里的 URL 条目也不在这里删（`harvest_sources`
    单独抽走 URL，mem0 侧的 `_EXTRACT_INSTRUCTIONS` 第 6 条要求条目不写来源）。

    **为什么把"删了几条陈述"返回出来**：调用方据此判断"这一块是不是本来就一次性的"
    （见 `memory.save_research`）。只看**剩余长度**判不出来 —— `- 事实一\\n- 事实二`
    去掉项目符号只剩十几个字，但它是完全正常的正文，按长度拦就是误杀。

    **为什么粒度是「句」而不是「行」，也不是「整段」**：
    - 整段丢弃会误杀 —— `observe_guide` 那条 fixture 的 `durable_points`
      （伽利略卫星 / 双筒望远镜 / 红光手电）就长在观测指南**里面**；
    - 行粒度也不够细 —— 压缩 agent 常把整份摘要输出成**一行长文本**，此时行内只要有
      一个时效词（"今晚"/"22:47"/"视直径"），整行连 durable 一起没了。实测后果是
      `save_research` 一条都写不出 → 那一轮的长期记忆**全部丢失**，
      比"漏一条时效"严重得多。句子才是一条独立成立的陈述，也才是"明天再看还对不对"
      这个判据真正的作用对象。
    """
    kept: list[str] = []
    dropped = 0
    for raw in content.splitlines():
        line = raw.strip()
        if not line or _SCAFFOLD_RE.match(line):
            continue                      # 排版，不算丢内容
        for sent in _SENT_SPLIT_RE.split(BULLET_RE.sub("", line)):
            s = sent.strip()
            if not s:
                continue
            if _NARRATION_RE.search(s) or _EPHEMERAL_RE.search(s):
                dropped += 1              # 真的丢了内容
                continue
            kept.append(s)
    if not dropped:
        # **一条都没删 → 原样返回，字节级不动。**
        # 不这么做的话，句子切分后用 `\n` 重排会**静默改变**喂给 mem0 的文本，
        # 即使一个字都没删。实测代价：两条 fixture 的 `cap_ok` 从 1.000/0.667 掉到
        # 0.000（存进去的条数变多、越过上限），而它们一个时效词都没命中 ——
        # 也就是说这个副作用在"本该零影响"的输入上产生了影响。
        # 过滤器该做的只有"删"，不该顺带重排正文。
        return content, 0
    return "\n".join(kept).strip(), dropped


def harvest_sources(content: str) -> list[str]:
    """从「## 📚 来源」小节抓 URL。没有该小节时退化为全文抓。

    确定性、无 LLM。修的是"metadata.sources 永远是 []"——实测 142 条记忆里 130 条
    的 sources 为空，因为 memory_save 工具从不传这个参数。

    注意它抓的是**整段回答**的 URL 列表：回答里绝大多数行标的都是「搜索结果」
    「APOD」这种名字，事实→URL 的对应关系本来就不可还原。所以来源是**主题级**的
    （存在 SQLite `topic_sources` 表），不是每条记忆各挂一份——历史上逐条挂，
    实测 81.6% 的挂载是重复的。
    """
    lines = content.splitlines()
    start = next((i for i, l in enumerate(lines) if _SOURCE_HEAD_RE.match(l)), None)
    # 来源小节到下一个同级/更高级标题为止
    if start is not None:
        block, level = [], len(lines[start]) - len(lines[start].lstrip("#"))
        for l in lines[start + 1:]:
            if l.lstrip().startswith("#"):
                if len(l) - len(l.lstrip("#")) <= level:
                    break
            block.append(l)
        scope = "\n".join(block)
    else:
        scope = content
    seen, out = set(), []
    for url in _URL_RE.findall(scope):
        u = url.rstrip(".,;:）)】》")
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out[:10]


def extract_json(text: str) -> dict | None:
    """从模型输出里提取 JSON 对象。处理 markdown 围栏、尾部杂文、字符串内字面换行。

    推理模型常输出"长思考 + 末尾一段 JSON"，且 reason 理由里可能用真实换行而非 \\n
    转义、JSON 后面还可能跟"谢谢"之类的杂文。这三种情况都会让朴素实现
    （整串解析 + 从末尾 { 盲目截到文本尾）失败。修复：
    1) json.loads(strict=False) 容忍字符串内的字面换行/制表符（LLM 高频犯错点）；
    2) 不再截到文本末尾，而是括号配对出完整的 {...} 块逐个解析（按出现顺序，
       通常是外层正式 JSON），既容忍 JSON 后跟杂文，也避免 reason 里的孤立 {
       被截取成残缺片段。

    解析不出来返回 None —— **调用方必须处理**，别直接下标取值。
    """
    if not text:
        return None
    text = text.strip().replace("```json", "```")
    if text.startswith("```") and "```" in text[3:]:
        text = text.split("```", 2)[1].strip()
    # 正序整串直接解析（content 就是干净 JSON 的最常见情形）
    try:
        return json.loads(text, strict=False)
    except (json.JSONDecodeError, ValueError):
        pass
    # 括号配对：跳过字符串内的 {}，收集每个深度归零的完整 {...} 块，逐个尝试
    blocks: list[str] = []
    start, depth = -1, 0
    in_str, esc = False, False
    for j, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = j
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                blocks.append(text[start:j + 1])
    for block in blocks:
        try:
            return json.loads(block, strict=False)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def bigrams(s: str) -> set[str]:
    """字符 bigram 集合。中文没空格，用字符级 n-gram 做相似度——不需要 jieba。"""
    s = re.sub(r"\s+", "", s)
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def bigram_overlap(needle: str, hay: str) -> float:
    """needle 的 bigram 有多大比例出现在 hay 里（包含度，不是 Jaccard）。

    用包含度而非 Jaccard：hay 通常比 needle 长得多，
    Jaccard 会被 hay 里的大量无关 bigram 稀释到极低。
    """
    a, b = bigrams(needle), bigrams(hay)
    return len(a & b) / len(a) if a else 0.0
