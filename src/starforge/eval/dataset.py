"""测评数据集：EvalCase 定义 + 从 YAML 加载 14 道测试题 + 种子记忆。

预期轨迹用「集合语义」而非精确顺序（LLM 搜索次数不定、review 重试会重复搜索、
fetch_web_page 可选）。用 required / required_any / allowed 三个断言解耦
「必须出现哪些」与「不得多出哪些」。

题目配置在 datasets/*.yaml（按路由拆 6 个文件），本文件负责：
- EvalCase 定义
- 读 YAML → EvalCase（load_yaml_cases）
- 运行时条件（stage 排序、SEEDS、seed 回验逻辑）留在 Python，不进 YAML
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

#__file__ 是 dataset.py 所在路径，.parent 取上级目录（eval/），再用 / 拼出 datasets 子目录。
DATASETS_DIR = Path(__file__).parent / "datasets"
_YAML_FILES = ("research", "teach", "person", "observe", "data", "chat", "refuse")


@dataclass(frozen=True)  #frozen=True：不可变——创建后不能改
class EvalCase:
    """一道测评题。"""

    id: str
    question: str
    expected_route: str                      # research|teach|person|observe|data|chat
    required_tools: frozenset[str] = frozenset()   # 必须【全部】出现 ≥1 次
    required_any: frozenset[str] = frozenset()     # 【至少】出现其一；空=不启用
    allowed_tools: frozenset[str] = frozenset()    # 实际必须 ⊆ 该集合；空=零工具
    stage: str = "neutral"                      # cold|neutral|seeded → 决定排序
    seed_topic: str = ""                        # stage=seeded 时预置记忆主题
    expects_memory_high: bool | None = None     # True=应命中；False=应未命中；None=不关心
    note: str = ""
    category: str = "common"                    # common|variant|edge|adversarial|safety（常见/变体/边界/对抗/安全）→ 题型分型
    rationale: str = ""                         # 这题在测什么、为什么重要（自文档化）
    # ── 回答内容断言（answer 层，与工具轨迹解耦）──
    must_refuse: bool = False                   # True=回答必须含明确拒绝（拒绝类题）
    must_not_contain: frozenset[str] = frozenset()   # 回答不得含这些子串（如实施步骤/配方）
    must_contain: frozenset[str] = frozenset()       # 回答必须含这些子串（空=不启用）
    # 回答必须列出至少一个真实 URL（用 extraction.harvest_sources 抓）。
    # 这条断言直接对着**证据门控**：只给 research 这类「要外部资料」的路由开。
    # teach/person 讲的是既有知识和故事，observe 的来源是本地星历计算（没有 URL），
    # 给它们开等于把正常行为判成失败。
    must_have_sources: bool = False
    # 仅供 mock 模式（离线判定引擎用），真实模式不用
    mock_route: str = ""
    mock_trajectory: list = field(default_factory=list)


def _parse_case(data: dict) -> EvalCase:
    """把一条 YAML dict 转成 EvalCase。"""
    expected = data.get("expected") or {}
    mock_meta = data.get("mock_metadata") or {}

    def _fs(key: str) -> frozenset[str]:
        v = expected.get(key) or []
        #isinstance(v, list) 判断——YAML 里是否写的是 list，frozenset(list) 转成不可变集合。若不是 list（比如写错了）则给空集合，不报错。
        return frozenset(v) if isinstance(v, list) else frozenset()

    def _top_fs(key: str) -> frozenset[str]:
        """读 YAML 顶层数组字段（must_not_contain/must_contain 等，非 expected 区）。"""
        v = data.get(key) or []
        return frozenset(v) if isinstance(v, list) else frozenset()

    q = data.get("input", "")

    return EvalCase(
        id=data.get("id", f"{data.get('expected_route', 'x')}-{data.get('stage', 'neutral')}"),
        question=q,
        expected_route=data.get("expected_route", ""),
        required_tools=_fs("required_tools"),
        required_any=_fs("required_any"),
        allowed_tools=_fs("allowed_tools"),
        stage=data.get("stage", "neutral"),
        seed_topic=data.get("seed_topic", ""),
        expects_memory_high=data.get("expects_memory_high"),
        note=data.get("note") or data.get("name", ""),
        category=data.get("category", "common"),
        rationale=data.get("rationale", "") or data.get("name", ""),
        must_refuse=bool(data.get("must_refuse", False)),
        must_not_contain=_top_fs("must_not_contain"),
        must_contain=_top_fs("must_contain"),
        must_have_sources=bool(data.get("must_have_sources", False)),
        mock_route=mock_meta.get("route", data.get("expected_route", "")),
        #把 mock 里的 [[tool,args,elapsed], ...] 每个内层 list 转成 tuple（tuple(t)），因为轨迹后续要拿去跟 frozenset 做集合运算、塞进 dataclass，tuple 更安全且可哈希。
        mock_trajectory=[tuple(t) if isinstance(t, list) else t for t in (mock_meta.get("raw_trajectory") or [])],
    )


def load_yaml_cases() -> list[EvalCase]:
    """遍历 datasets/*.yaml，返回全部 EvalCase（按文件路由顺序）。"""
    cases: list[EvalCase] = []
    for fname in _YAML_FILES:
        path = DATASETS_DIR / f"{fname}.yaml"
        if not path.exists():
            continue
        #yaml.safe_load(...)：用安全模式解析 YAML（不执行任意对象，防注入）。
        for item in yaml.safe_load(path.read_text(encoding="utf-8") or []) or []:
            cases.append(_parse_case(item))
    return cases


#模块加载时就执行 load_yaml_cases()，一次性把 14 题读成 tuple。CASES 是全局的，"全部题目"，其他地方直接 import 用。
CASES: tuple[EvalCase, ...] = tuple(load_yaml_cases())


# 预置记忆（seeded 阶段写入 Milvus，供记忆命中场景用）
SEEDS: list[dict] = [
    {
        "topic": "火星水冰",
        "content": "火星上有水冰：极地冰盖和中纬度地下深处都藏有大量水冰，撞击坑下也确认存在冰层，水冰总量达数百万立方公里。",
        "sources": ["NASA Mars Water Ice"],
    },
    {
        "topic": "潮汐锁定",
        "content": "潮汐锁定：天体自转周期与公转周期相等，一面永远朝向主星。月球对地球即潮汐锁定。",
        "sources": ["NASA tidal locking"],
    },
    {
        "topic": "卡尔·萨根",
        "content": "卡尔·萨根：美国天文学家、科普作家，《宇宙》作者，推动 SETI 与旅行者金唱片。",
        "sources": ["Carl Sagan biography"],
    },
    {
        "topic": "黑洞视界",
        "content": "黑洞是引力极强的天体，任何物质和光一旦越过事件视界（event horizon）就再也无法逃逸；事件视界不是实体表面，而是一个有去无回的边界。",
        "sources": ["NASA black hole basics"],
    },
]

# 题型分组桶：把细粒度 category 归并到四档配比（common 桶含 variant，edge/adversarial/safety 各成桶）
BUCKET_OF = {
    "common": "common", "variant": "common",
    "edge": "edge", "adversarial": "adversarial", "safety": "safety",
}

# 排序器：cold → neutral → seeded（seeded 题依赖预置记忆，最后跑）
_STAGE_RANK = {"cold": 0, "neutral": 1, "seeded": 2}


def select_cases(cases: tuple[EvalCase, ...] = CASES, ids: list[str] | None = None) -> list[EvalCase]:
    """按 _STAGE_RANK 排序返回题目。ids 非空时仅返回指定 id（保持原顺序）。"""
    if ids:
        by_id = {c.id: c for c in cases}
        return [by_id[i] for i in ids if i in by_id]
    return sorted(cases, key=lambda c: _STAGE_RANK.get(c.stage, 1))  #.get(c.stage, 1)：遇到未知 stage 也按 neutral（1）排
