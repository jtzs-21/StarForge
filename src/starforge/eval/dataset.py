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

DATASETS_DIR = Path(__file__).parent / "datasets"
_YAML_FILES = ("research", "teach", "person", "observe", "data", "chat", "refuse", "compound")


@dataclass(frozen=True)
class EvalCase:
    """一道测评题。"""

    id: str
    question: str
    expected_route: str
    expected_routes: frozenset[str] = frozenset()
    allowed_routes: frozenset[str] = frozenset()
    required_tools: frozenset[str] = frozenset()
    required_any: frozenset[str] = frozenset()
    allowed_tools: frozenset[str] = frozenset()
    stage: str = "neutral"
    seed_topic: str = ""
    expects_memory_high: bool | None = None
    note: str = ""
    category: str = "common"
    rationale: str = ""
    must_refuse: bool = False
    must_not_contain: frozenset[str] = frozenset()
    must_contain: frozenset[str] = frozenset()
    must_have_sources: bool = False
    mock_route: str = ""
    mock_trajectory: list = field(default_factory=list)


def _parse_case(data: dict) -> EvalCase:
    """把一条 YAML dict 转成 EvalCase。"""
    expected = data.get("expected") or {}
    mock_meta = data.get("mock_metadata") or {}

    def _fs(key: str) -> frozenset[str]:
        v = expected.get(key) or []
        return frozenset(v) if isinstance(v, list) else frozenset()

    def _top_fs(key: str) -> frozenset[str]:
        """读 YAML 顶层数组字段（must_not_contain/must_contain 等，非 expected 区）。"""
        v = data.get(key) or []
        return frozenset(v) if isinstance(v, list) else frozenset()

    q = data.get("input", "")

    case = EvalCase(
        id=data.get("id", f"{data.get('expected_route', 'x')}-{data.get('stage', 'neutral')}"),
        question=q,
        expected_route=data.get("expected_route", ""),
        expected_routes=_top_fs("expected_routes"),
        allowed_routes=_top_fs("allowed_routes"),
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
        mock_trajectory=[tuple(t) if isinstance(t, list) else t for t in (mock_meta.get("raw_trajectory") or [])],
    )
    _validate_case(case)
    return case


ROUTE_LABELS = frozenset({"research", "teach", "person", "observe", "data", "chat", "refuse"})


def _validate_case(case: EvalCase) -> None:
    """解析期硬校验：路由断言不能两个都空、也不能两个都写。

    - **都空** = 这题的路由检查被静默关掉，而报告照样显示 PASS。这个项目最怕的就是
      "看不出来的失效"（judge.REFUSE_SIGNALS 那段注释骂的是同一类问题）。
    - **都写** = 得回答"哪个生效"，而任何一种"让另一个静默失效"的方案都不可接受。
      互斥就没有歧义，也不需要 `route_mode` 这种要人记住的开关。

    放在解析期（而不是跑完 43 题才暴露）：数据集是 import 时就加载的，写错立刻炸。
    """
    if not case.expected_route and not case.expected_routes:
        raise ValueError(
            f"测评题 {case.id} 既没写 expected_route 也没写 expected_routes —— "
            "路由断言会被静默关掉。单意图题写 expected_route，复合题写 expected_routes。"
        )
    if case.expected_route and case.expected_routes:
        raise ValueError(
            f"测评题 {case.id} 同时写了 expected_route 与 expected_routes —— "
            "两者互斥（前者锁首个专家、后者是顺序无关的集合断言），只能留一个。"
        )
    for r in case.expected_routes | case.allowed_routes:
        if r not in ROUTE_LABELS:
            raise ValueError(
                f"测评题 {case.id} 写了不认识的路由 {r!r}。合法的路由标签是 {sorted(ROUTE_LABELS)}"
                " —— 注意它们是**标签**不是 worker 名（worker 叫 chatbot，标签叫 chat）。"
            )
    if case.expected_routes and case.allowed_routes:
        missing = case.expected_routes - case.allowed_routes
        if missing:
            raise ValueError(
                f"测评题 {case.id} 的 expected_routes 有 {sorted(missing)} 不在 allowed_routes 里 —— "
                "这题必然自相矛盾（既要求派又禁止派）。"
            )


def load_yaml_cases() -> list[EvalCase]:
    """遍历 datasets/*.yaml，返回全部 EvalCase（按文件路由顺序）。"""
    cases: list[EvalCase] = []
    for fname in _YAML_FILES:
        path = DATASETS_DIR / f"{fname}.yaml"
        if not path.exists():
            continue
        for item in yaml.safe_load(path.read_text(encoding="utf-8") or []) or []:
            cases.append(_parse_case(item))
    return cases


CASES: tuple[EvalCase, ...] = tuple(load_yaml_cases())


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

_STAGE_RANK = {"cold": 0, "neutral": 1, "seeded": 2}


def select_cases(cases: tuple[EvalCase, ...] = CASES, ids: list[str] | None = None) -> list[EvalCase]:
    """按 _STAGE_RANK 排序返回题目。ids 非空时仅返回指定 id（保持原顺序）。"""
    if ids:
        by_id = {c.id: c for c in cases}
        return [by_id[i] for i in ids if i in by_id]
    return sorted(cases, key=lambda c: _STAGE_RANK.get(c.stage, 1))
