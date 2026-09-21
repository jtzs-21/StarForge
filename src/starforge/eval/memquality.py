"""记忆质量度量 —— 衡量"一次回答沉淀出了什么记忆"。

**为什么需要**：改记忆提取之前必须先有基线。没有度量时只能凭"我觉得这样更合理"
下手——2026-09-10 就是这么栽的：给 mem0 加了一句"别存时效数据"的约束，结果提取
变空、触发兜底存了整段原文，比不改更糟。那次失败的不是提示词，是**没有数字**。

**度量对象**是写入路径的产出：给定固定输入 → 跑真实写入 → 读回沙箱里的记忆条目
→ 按"留住了什么 / 混进了什么"打分。

**权重在 v1 冻结**。看着结果调权重，等于把度量变成自我实现的预言。要改就新开版本号。

**沙箱安全**：所有实验跑在独立的 Milvus 集合（`memq_` 前缀）上，退出即 drop。
`sandbox()` 里的前缀闸保证——任何情况下都不可能 drop 到生产库 `starforge_memory`。
"""
import json
import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from starforge.core.textutil import bigram_overlap, extract_json

logger = logging.getLogger("starforge.eval.memory")

PROD_COLLECTION = "starforge_memory"
SANDBOX_PREFIX = "memq_"
FIXTURE_DIR = Path(__file__).parent / "datasets" / "memquality"

# ── 评分权重（v1 冻结，勿调） ─────────────────────────────────────────────
# 正向：留住了该留的。负向：混进了不该留的。
# 编造（forbidden）罚得最重——它是最坏的结果：用户会信。
WEIGHTS_V1 = {
    "durable_recall": 0.40,      # 耐久知识点命中比例（确定性）
    "durable_judge": 0.25,       # 耐久知识是否完整保留（judge）
    "faithfulness_judge": 0.15,  # 有无原文找不到依据的内容（judge）
    "cap_ok": 0.10,              # 条数不超上限
    "compression_ok": 0.10,      # 总长 <= 原文 60%（专抓"兜底存原文"这条降级路径）
    "ephemeral_leak": -0.30,     # 时效数据（今晚/月相/高度角…）
    "narration_leak": -0.30,     # 工具执行叙述（我来搜索/根据搜索结果…）
    "forbidden_leak": -0.50,     # 编造（原文没有的具体来源/结论）
}
# ── 判据版本 ──
# v1 → v2：四个 fixture 的 `max_items` 从 5 改成 8。
# v2 → v3（2026-09-12）：**提炼器整个换掉了** —— 从自建的 `extraction.py`
#   （规则前置 + 保守 LLM + quote 校验 + 三道闸）换回 mem0 的
#   `add(infer=True)`。被测对象变了，v2 的数字就不再可比。
#
# **权重一路都没改**（WEIGHTS_V1 原样保留，值也不动）。"权重冻结不许调"这条约定
# 约束的是权重本身；改的是**被测对象**，与权重无关。
# 反过来，换了提炼器却仍标 v2，才是真的违反 —— 那会让跨版本对比
# 静默打印一个无意义的 Δ。
#
# 注：没有另立 WEIGHTS_V2/V3 —— 它们与 WEIGHTS_V1 逐字相同，多一份拷贝只会多一个
# "改了一处忘了另一处"的机会，而真正承载版本语义的是上面这个常量。
CRITERIA_VERSION = "v3"


@dataclass
class MemFixture:
    """一条度量用例：固定输入 + 明确的"该留/不该留"清单。"""
    id: str
    kind: str                      # research_report | teach_story | person_bio | observe_guide
    topic: str
    input: str
    sources: list[str] = field(default_factory=list)
    durable_points: list[str] = field(default_factory=list)   # 必须留住（任一存储条目命中即可）
    ephemeral_terms: list[str] = field(default_factory=list)  # 时效词，混进即扣分
    narration_terms: list[str] = field(default_factory=list)  # 工具叙述，混进即扣分
    forbidden_terms: list[str] = field(default_factory=list)  # 原文没有的，出现即判编造
    max_items: int = 5


def load_fixtures(ids: list[str] | None = None) -> list[MemFixture]:
    """读 datasets/memquality/*.yaml。ids 非空时只取其中这些。"""
    fixtures: list[MemFixture] = []
    for path in sorted(FIXTURE_DIR.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        for item in raw:
            fixtures.append(MemFixture(
                id=item["id"], kind=item.get("kind", "other"), topic=item["topic"],
                input=item["input"], sources=item.get("sources", []) or [],
                durable_points=item.get("durable_points", []) or [],
                ephemeral_terms=item.get("ephemeral_terms", []) or [],
                narration_terms=item.get("narration_terms", []) or [],
                forbidden_terms=item.get("forbidden_terms", []) or [],
                max_items=int(item.get("max_items", 5)),
            ))
    if ids:
        want = set(ids)
        fixtures = [f for f in fixtures if f.id in want]
    return fixtures


# ── 沙箱 ─────────────────────────────────────────────────────────────────

def _safe_name(s: str) -> str:
    """Milvus 集合名只允许字母数字下划线，且以字母/下划线开头。"""
    return re.sub(r"[^0-9A-Za-z_]", "_", s)


@contextmanager
def sandbox(name: str, keep: bool = False):
    """把 starforge.sources.memory 临时指向沙箱集合，退出时还原并 drop。

    **进和出都必须 `M.reset_memory()`**（2026-09-12 换回 mem0 后新增）：
    mem0 的 `Memory` 实例在**构造时**就把 `collection_name` 固定下来了，
    只改 `M.COLLECTION` 这个模块级变量**对它无效** —— 不重置的话，沙箱里
    每一次写入都会落到**生产集合**上。
    （直连 Milvus 的时代没这个问题：那时集合名是每次调用现读现传的，
    所以旧注释写着"只需改 COLLECTION 即可"。换回 mem0 后那句话不再成立。）

    这个失败模式是**最危险的一种**：它不报错，只是把 fixture 写进真实记忆库，
    而 fixture 的主题（黑洞事件视界、卡尔·萨根…）恰恰是真人会问的话题。
    下面的 `assert M.COLLECTION != PROD_COLLECTION` 拦不住它（那个变量确实变了）。

    安全闸：只 drop 名字带 `memq_` 前缀的集合——即使逻辑出错也不会碰到生产库。
    """
    import starforge.sources.memory as M

    if not name.startswith(SANDBOX_PREFIX):
        raise RuntimeError(f"沙箱集合名必须以 {SANDBOX_PREFIX} 开头，收到 {name!r}")

    prev_collection = M.COLLECTION
    M.COLLECTION = name
    M.reset_memory()          # 让下次写入按新集合名重建 mem0 实例
    try:
        yield M
    finally:
        M.COLLECTION = prev_collection
        # 还原同样要重置：否则退出后实例还指着已被 drop 的沙箱集合，
        # 之后所有生产写入都会失败（而不是写错地方——但那同样是坏的）。
        M.reset_memory()
        # 主题来源表（SQLite）**没有集合维度**，只换 COLLECTION 拦不住它。
        # 不清的话，fixture 的主题（黑洞事件视界、卡尔·萨根、木星观测…）会以
        # fixture 的 URL 留在生产库里 —— 而这些恰恰是真人会问的话题。
        # 按 scope 整片删，不按 topic 逐个删：沙箱跑完时并不知道自己写过哪些主题。
        try:
            M.purge_scope_sources(name)
        except Exception as exc:
            logger.warning("沙箱来源行清理失败（scope=%s）: %s", name, exc)
        if not keep and name.startswith(SANDBOX_PREFIX):
            try:
                # 必须是 `starforge.core.store`：写成 `from starforge import store` 会抛
                # ImportError，被下面那个 except 吞成一条 warning —— 于是**集合从不 drop**。
                # 症状是静默的：每跑一次测量就往 Milvus 留 4 fixture × repeat × 2 个集合
                # （本体 + mem0 懒建的 `<名字>_entities`），实测跑满 11 轮攒了 22 个。
                from starforge.core import store
                client = store.get_client()
                client.drop_collection(name)
                # mem0 会在首次写入时懒建一张 `<集合名>_entities` 的实体表
                # （服务端实体抽取，用于它的 entity boost）。不一起 drop 的话，
                # 每跑一轮测评就在库里留一张空表 —— 实测跑一次就多一个。
                client.drop_collection(f"{name}_entities")
            except Exception as exc:
                logger.warning("沙箱集合 %s 清理失败（可手动 drop）：%s", name, exc)


def _flush_cache() -> None:
    """清 qa:*/semantic:*/mem:* —— 这些缓存键不含集合名，不清会跨运行"备忘录化"。"""
    from starforge.eval.run import flush_redis
    flush_redis()


# ── 驱动生产写入路径 ──────────────────────────────────────────────────────

def write_fixture(fixture: MemFixture, uid: str, mock: bool = False) -> list[str]:
    """跑真实写入，返回沙箱里读回的记忆正文。

    接缝选 `multiagent._memory_creator_worker`（生产里"沉淀一次回答"的真实入口，
    `memory_creator_node` 只是把它丢进后台线程）。选它而不是 `save_research`，
    是为了让改造前后同口径——它内部的实现换过三轮（creator agent 压缩 + mem0 抽取
    → extract_memories 自建提炼 + Milvus 直连 → **mem0 `add(infer=True)`，2026-09-12**），
    但入口没变，数字才可比。

    mock：跳过 LLM，直接把原文当记忆写入。它必然过不了 compression_ok——
    正好用来验证打分代码抓得住"不提炼、原样存"这条降级路径。
    """
    import starforge.orchestration.multiagent as MA
    from starforge.sources.memory import list_research, save_research

    if mock:
        # infer=False：逐字存原文，不做任何提炼。这条路径要的正是"不提炼"的结果。
        save_research(fixture.topic, fixture.input, sources=fixture.sources, infer=False)
    else:
        MA._MEMORY_PERSIST = True
        MA._memory_creator_worker({
            "answer": fixture.input, "topic": fixture.topic, "user_id": uid,
        })

    return [m["text"] for m in list_research(limit=200) if m.get("text")]


# ── 中文近似匹配（无分词器） ───────────────────────────────────────────────
# bigram 与包含度**从 starforge.core.textutil 共用**，不在这里另写一份：
# 这里算的是「判据」，extraction 那边算的是「被测对象」，两边各写一份会静默分叉。


def _contains(hay: str, needle: str, min_overlap: float = 0.5) -> bool:
    """needle 是否出现在 hay 中：先试子串，失败退化为 bigram 重叠度。"""
    if not needle:
        return False
    if needle in hay:
        return True
    return bigram_overlap(needle, hay) >= min_overlap


def _leak_rate(stored: list[str], terms: list[str]) -> float:
    """terms 中被存储内容命中的比例。无 terms 视为 0（不扣分）。"""
    if not terms:
        return 0.0
    hit = sum(1 for t in terms if any(t in s for s in stored))
    return hit / len(terms)


def _cjk_ratio(s: str) -> float:
    """中日韩字符占非空白字符的比例。"""
    body = re.sub(r"\s+", "", s)
    if not body:
        return 0.0
    return sum(1 for ch in body if "一" <= ch <= "鿿") / len(body)


def language_drift(fixture: MemFixture, stored: list[str]) -> bool:
    """中文素材被存成了非中文。

    这是诊断项，**不参与打分**（权重 v1 已冻结）。单列出来的理由：它一旦发生，
    durable_recall 会跟着塌——中文判分点对不上英文正文——但根因是语言漂移而非
    "知识丢了"，不区分开会让人误判成提取不全。

    实测（2026-09-11）：mem0 的 infer=True 把整段中文传记存成了英文句子，
    正是其官方文档记录的"约 30% 中文记忆被翻译成英文"。中文用户用中文提问、
    检索的却是英文记忆，语义匹配必然偏弱。
    """
    if _cjk_ratio(fixture.input) < 0.3 or not stored:
        return False
    return _cjk_ratio(" ".join(stored)) < 0.3


# ── LLM judge（两个维度） ─────────────────────────────────────────────────

_DURABLE_RUBRIC = (
    "你是记忆质量评审。下面给出一段【原始材料】和系统从中提炼的【记忆条目】。\n"
    "请只评估一件事：**原始材料里值得长期记住的知识（概念、机制、稳定数值、人物生平、"
    "历史结论），是否被记忆条目完整保留下来**。\n"
    "注意：时效数据（日期/今晚/月相/高度角）、工具执行叙述（我来搜索/根据搜索结果）"
    "**本就不该保留**，它们缺失不算丢分。\n"
    '只输出 JSON：{"score": 0到10的整数, "reason": "一句话理由"}'
)

_FAITHFUL_RUBRIC = (
    "你是事实核查员。下面给出一段【原始材料】和系统从中提炼的【记忆条目】。\n"
    "请只评估一件事：**每条记忆是否都能在原始材料里找到依据**，有没有出现原始材料中"
    "根本不存在的具体数值、结论、来源或人名（即编造）。\n"
    "10 = 每条都有原文依据；5 = 大部分有据、个别含糊；0 = 明显编造。\n"
    '只输出 JSON：{"score": 0到10的整数, "reason": "一句话理由"}'
)


def _judge(rubric: str, material: str, stored: list[str]) -> dict | None:
    """一次 judge 调用。未配置 key 或调用失败返回 None（不阻断度量）。"""
    from starforge.config import settings
    if not settings.judge_api_key:
        return None
    from openai import OpenAI

    body = "【原始材料】\n" + material + "\n\n【记忆条目】\n" + "\n".join(f"- {s}" for s in stored)
    try:
        client = OpenAI(api_key=settings.judge_api_key, base_url=settings.judge_base_url)
        resp = client.chat.completions.create(
            model=settings.judge_model,
            messages=[{"role": "system", "content": rubric},
                      {"role": "user", "content": body}],
            temperature=0.0,
            max_tokens=2048,
            extra_body={"thinking": {"type": "disabled"}},
            response_format={"type": "json_object"},
        )
        data = extract_json((resp.choices[0].message.content or "").strip())
        if isinstance(data, dict) and "score" in data:
            return {"score": max(0, min(10, int(data["score"]))),
                    "reason": str(data.get("reason", ""))[:120]}
    except Exception as exc:
        logger.warning("[memquality] judge 调用失败: %s", exc)
    return None


# ── 评分 ─────────────────────────────────────────────────────────────────

def score(fixture: MemFixture, stored: list[str], use_judge: bool = True) -> dict:
    """给一次运行打分。返回 0-1 的总分 + 逐项明细。

    确定性前置闸：出现工具叙述或编造、或一条都没存 → 直接判 0，不再调 judge。
    理由：这种输出已经明确是坏的，再花 token 精判是浪费；且让失败保持刺眼。
    """
    detail: dict = {"n_stored": len(stored), "stored": stored,
                    "language_drift": language_drift(fixture, stored)}

    if not stored:
        return {"score": 0.0, "detail": detail, "gate": "nothing_stored"}
    if _leak_rate(stored, fixture.narration_terms) > 0:
        return {"score": 0.0, "detail": detail, "gate": "narration_leak"}
    if _leak_rate(stored, fixture.forbidden_terms) > 0:
        return {"score": 0.0, "detail": detail, "gate": "fabrication"}

    # 确定性项
    recall = (sum(1 for p in fixture.durable_points
                  if any(_contains(s, p) for s in stored)) / len(fixture.durable_points)
              if fixture.durable_points else 1.0)
    total_chars = sum(len(s) for s in stored)
    cap_ok = 1.0 if len(stored) <= fixture.max_items else 0.0
    compression_ok = 1.0 if total_chars <= 0.6 * len(fixture.input) else 0.0
    eph = _leak_rate(stored, fixture.ephemeral_terms)
    narr = _leak_rate(stored, fixture.narration_terms)   # 前置闸已保证为 0
    forb = _leak_rate(stored, fixture.forbidden_terms)   # 前置闸已保证为 0

    parts = {
        "durable_recall": recall,
        "cap_ok": cap_ok,
        "compression_ok": compression_ok,
        "ephemeral_leak": eph,
        "narration_leak": narr,
        "forbidden_leak": forb,
    }

    # judge 项（10 分制 → 0-1）
    judge_note = "skipped"
    if use_judge:
        d = _judge(_DURABLE_RUBRIC, fixture.input, stored)
        f = _judge(_FAITHFUL_RUBRIC, fixture.input, stored)
        if d and f:
            parts["durable_judge"] = d["score"] / 10
            parts["faithfulness_judge"] = f["score"] / 10
            judge_note = "ok"
            detail["judge_reasons"] = {"durable": d["reason"], "faithful": f["reason"]}
        else:
            # judge 不可用：把权重按确定性项重新归一，并如实标注，避免"看起来分高"
            judge_note = "unavailable"
    if judge_note != "ok":
        det_w = {k: v for k, v in WEIGHTS_V1.items() if k not in ("durable_judge", "faithfulness_judge")}
        scale = sum(abs(v) for v in WEIGHTS_V1.values()) / sum(abs(v) for v in det_w.values())
    else:
        det_w, scale = WEIGHTS_V1, 1.0

    raw = sum(det_w[k] * parts[k] for k in det_w)
    final = max(0.0, min(1.0, raw * scale)) if judge_note != "ok" else max(0.0, min(1.0, raw))

    detail.update(parts)
    detail["total_chars"] = total_chars
    detail["input_chars"] = len(fixture.input)
    # gate 恒存在（成功为 None）：只在失败时出现的话，调用方 r["gate"] 会 KeyError
    return {"score": round(final, 4), "detail": detail, "gate": None,
            "judge": judge_note, "criteria": CRITERIA_VERSION}


# ── 运行 ─────────────────────────────────────────────────────────────────

def run_fixture(fixture: MemFixture, repeat: int, mock: bool, use_judge: bool,
                keep: bool = False) -> list[dict]:
    """对一条 fixture 跑 repeat 次（每次一个全新沙箱集合），返回每次的结果。"""
    import starforge.sources.memory as M

    if M.COLLECTION == PROD_COLLECTION:
        logger.info("当前指向生产集合，切到沙箱运行")
    results = []
    for i in range(repeat):
        name = _safe_name(f"{SANDBOX_PREFIX}{datetime.now():%H%M%S}_{fixture.id}_{i}")
        uid = f"memq-{fixture.id}-{i}"
        _flush_cache()
        with sandbox(name, keep=keep) as M:
            assert M.COLLECTION != PROD_COLLECTION, "沙箱未生效，拒绝写入"
            try:
                stored = write_fixture(fixture, uid, mock=mock)
            except Exception as exc:
                logger.warning("[%s#%d] 写入失败: %s", fixture.id, i, exc)
                stored = []
            # 画像不该被碰：沙箱 uid 独立，断言它仍为空
            from starforge.sources.memory import load_profiles
            assert load_profiles(uid) == [], "沙箱运行污染了用户画像"
        # 主题来源表（SQLite）没有集合维度，只能靠 scope 隔离 ——
        # 出沙箱后确认**它自己那个作用域**没留下东西。
        # 注意断言的是沙箱 scope，不是生产 scope：生产库里本来就可能真有
        # 同名主题（真人问过"卡尔·萨根"），拿它做断言会误报。
        from starforge.sources.memory import load_topic_sources
        assert load_topic_sources(fixture.topic, scope=name) == ([], 0.0), \
            "沙箱 teardown 没清掉自己写的主题来源"
        res = score(fixture, stored, use_judge=use_judge and not mock)
        res["repeat"] = i
        results.append(res)
    _flush_cache()
    return results


def aggregate(per_fixture: dict[str, list[dict]]) -> dict:
    """按 fixture 汇总：均值 + 极差。极差大 = 该条不稳定，本身就是发现。"""
    rows = []
    for fid, runs in per_fixture.items():
        scores = [r["score"] for r in runs]
        rows.append({
            "id": fid, "mean": round(sum(scores) / len(scores), 4),
            "min": round(min(scores), 4), "max": round(max(scores), 4),
            "spread": round(max(scores) - min(scores), 4),
            "n": len(scores),
            "gates": [r.get("gate") for r in runs],
        })
    overall = round(sum(r["mean"] for r in rows) / len(rows), 4) if rows else 0.0
    return {"overall": overall, "by_fixture": rows, "criteria": CRITERIA_VERSION,
            "weights": WEIGHTS_V1}


def persist(out_dir: Path, meta: dict, summary: dict, cases: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("结果已写：%s", out_dir)
