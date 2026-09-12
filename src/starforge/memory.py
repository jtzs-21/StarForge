"""
长期记忆模块 —— Mem0 负责写入与检索，直连 Milvus 负责管理查询

设计思路（ L0-L3 语义金字塔）：
  L0 原始对话   → LangGraph conversation 字段（短期）
  L1 原子事实   → **Mem0 `add(infer=True)`** 内部 LLM 自动提取（2026-09-12 换回）
  L2 场景块     → Milvus 向量库（长期，跨会话），中文 analyzer + BM25 + 稠密向量
  L3 用户画像   → SQLite user_profile 表（家乡/兴趣/偏好）

**职责怎么分的**（这是本模块最容易看错的地方）：

| 操作 | 走谁 | 为什么 |
|---|---|---|
| 写入（`save_research`） | **mem0 `add()`** | 提炼交给它，我们的 `extraction.py` 已删 |
| 检索（`search_research`） | **mem0 `search()`** | 它内部做 dense+BM25 融合 |
| 列表/主题/计数/按主题删 | **直连 Milvus**（`store.py`） | 纯管理查询，前端与响应模型依赖其精确形状 |

`store.py` 因此**保留**，没有被删除 —— 它仍是上面那一列管理查询的底座。

**为什么换回 mem0**（2026-09-12）：用户要求「直接用 mem0，不搞这么麻烦了」。
自建的 `extraction.py` 是一整套提示词 + 规则 + 三道闸，维护成本高。
换回的可行性建立在一条实测事实上：**mem0 2.0.18 的 Milvus schema 与我们的集合
字段名完全一致**（`id`/`vectors`/`metadata`/`text`/`sparse`），所以它直接复用
现有集合，196 条记忆不迁移、不重算 embedding；而且我们集合的 `text` 字段带
**中文 analyzer**，比 mem0 自建集合（不带）分词更好。

**必须知道的两个坑**（都会静默失败，不会报错）：
1. mem0 从 `metadata["data"]` 读正文（`milvus.py:141,305`）。我们自建的记忆
   原本没有这个键，2026-09-12 已用 `backfill_memory_metadata.py` 回填完毕。
   将来若有别的写入路径绕过 mem0，记得同步补 `data`，否则那些记忆对 mem0 隐形。
2. `Memory.add()` 没接线 `use_input_language`（`main.py:948` 调用时没传），
   所以"不要翻译成英文"只能靠 `add(prompt=...)` 进 `## Custom Instructions`。
   实测带 prompt 时保持中文，但这**不是强保证**。
"""

import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# 必须在 import mem0 之前禁用遥测：mem0.telemetry 在模块导入时读取这个变量
os.environ["MEM0_TELEMETRY"] = "false"

from mem0 import Memory
import mem0.memory.main as _mem0_main

# ── 打掉 mem0 的英文词形还原（必须在这里，早于任何写入） ────────────────────
#
# mem0 用英式 spaCy 给 BM25 做词形还原，把结果写进 `text_lemmatized`；
# 而写入时它用 `text_lemmatized or data` 填 `text` 字段（`milvus.py:141`）。
# 问题在于 **spaCy 的英文模型会把中文从第一个 ASCII 边界截断**，返回一个
# 非空残片 —— 非空就不会回退到 data，于是残片覆盖掉正确正文：
#
#   '观测木星前需让眼睛适应黑暗约 20 分钟，要用也请用红光手电'
#     → '观测木星前需让眼睛适应黑暗约 20'        ← 后半句没了
#
# 而 `text` 正是 Milvus BM25 的索引字段，也是 `list_research` 给界面看的字段。
# 纯中文的句子会返回空串（被 `or` 兜回原文，安全），**只有含数字或英文的才会
# 被截断** —— 所以它看起来像"偶发"，很容易被误判成已修复（2026-09-12 实测：
# 只抽样纯中文会得出"不复现"的错结论）。
#
# 我们集合的 BM25 本来就靠 Milvus 服务端的**中文 analyzer**，不需要这层英文还原，
# 所以把它换成恒等函数。**用 import 打补丁而不是改 site-packages**：
# 依赖装在哪台机器上不由我们决定，补丁必须跟着代码走。
#
# `main.py:68` 是 `from ... import lemmatize_for_bm25`，绑在它自己的模块命名空间里，
# 所以必须打 `mem0.memory.main` 这个名字，打 `mem0.utils.lemmatization` 没用。
# 这个补丁有回归测试守着（`tests/test_mem0_compat.py`）：一旦 mem0 改了导入方式，
# 补丁会静默失效，而失效的表现是"中文记忆在界面上被截断"，**不会报错**。
_mem0_main.lemmatize_for_bm25 = lambda text: text

from starforge import store
from starforge.cache import cache_get, cache_set, invalidate_qa_for_topic
from starforge.config import settings

logger = logging.getLogger("starforge")

# 数据库文件位置：项目根目录下的 starforge_memory.db
DB_PATH = Path(__file__).parent.parent.parent / "starforge_memory.db"

# Milvus collection 名（模块级可变：测评沙箱会临时改成 memq_ 前缀的集合）
COLLECTION = store.COLLECTION_DEFAULT
# 单用户身份：从配置读（settings.user_id，默认 starforge），改 .env USER_ID 即可换身份
USER_ID = settings.user_id

_mem: Memory | None = None
# 懒加载需加锁：LangGraph 的同步节点跑在工作线程，后台记忆线程又是另一个线程。
# 无锁时两个线程可同时通过 `_mem is None`，各建一个 Memory 实例。
_mem_lock = threading.Lock()


# 已确认存在的集合名。每次写入都调 has_collection 要多一次网络往返，
# 缓存下来；沙箱换了集合名会走新的 key，不会误判。
_ensured: set[str] = set()
_ensure_lock = threading.Lock()


def _ensure_collection(client) -> None:
    """**由我们建表**，保证 `text` 字段带中文 analyzer（线程安全）。

    **为什么不能让 mem0 建**：它的 `create_col` 建 `text` 字段时只给
    `enable_analyzer=True`、**不给 `analyzer_params`**
    （`mem0/vector_stores/milvus.py:97`）→ Milvus 退回标准分词器 → 中文几乎
    不切词（"木星大红斑是木星上最大的反气旋风暴"是一个整 token）→ **BM25 恒为 0**。
    而 mem0 的检索是 dense + BM25 融合，这一路哑了就只剩语义。

    而且**事后补不回来**：`analyzer_params` 建完之后不允许修改
    （`alter_collection_field` 报 `analyzer_params does not allow update`），
    想换只能 drop 整个集合重建。所以必须**第一次就建对**。

    这个失败**只在空 Milvus（全新部署）上出现** —— 已有集合的部署一切正常，
    冒烟和 40 题测评全都测不出来，只在别人的机器上第一次跑时炸，而且不报错。
    所以它必须有测试守着：`tests/test_mem0_compat.py::
    test_get_memory_ensures_collection_before_constructing`（顺序）与
    `tests/test_store.py::test_collection_created_with_chinese_analyzer`（分词器）。

    调用点从 `save_research`（每次写入）挪到了 `_get_memory()`（每次构造实例）：
    换回 mem0 后写入不再经过我们，`_get_memory()` 是**唯一同时覆盖写入与检索**
    的入口。因此 `_ensured` 这个缓存现在每个进程最多命中一次，留着是为了
    与沙箱换集合名的场景保持一致（沙箱会 `reset_memory()`，见它的说明）。
    """
    if COLLECTION in _ensured:
        return
    with _ensure_lock:
        if COLLECTION not in _ensured:
            store.create_collection(client, COLLECTION)
            _ensured.add(COLLECTION)


def _get_memory() -> Memory:
    """懒加载 Mem0（连接 Milvus + 阿里云 embedding + DeepSeek 提取）。线程安全。"""
    global _mem
    if _mem is not None:      # 快路径：已初始化则不加锁
        return _mem
    with _mem_lock:
        if _mem is None:      # 双检：等锁期间可能已被其他线程建好
            # 建表必须在构造 mem0 **之前**：它看到集合已存在就直接复用，
            # 看到不存在就自己建一个不带中文 analyzer 的（见 _ensure_collection）
            _ensure_collection(store.get_client())
            _mem = Memory.from_config({
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": settings.deepseek_model,
                        "api_key": settings.deepseek_api_key,
                        "openai_base_url": settings.deepseek_base_url,
                    },
                },
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": settings.embedding_model,
                        "api_key": settings.embedding_api_key,
                        "openai_base_url": settings.embedding_base_url,
                        "embedding_dims": 1024,
                    },
                },
                "vector_store": {
                    "provider": "milvus",
                    "config": {
                        "url": settings.milvus_uri,
                        "token": "",
                        "collection_name": COLLECTION,
                        "embedding_model_dims": 1024,
                        "metric_type": "COSINE",
                    },
                },
            })
    return _mem


def reset_memory() -> None:
    """丢弃缓存的 Memory 实例，下次调用按当前 `COLLECTION` 重建。

    **测评沙箱必须调它**：`Memory` 在构造时就把 `collection_name` 固定下来了，
    沙箱只改 `COLLECTION` 全局变量是**不生效**的 —— 不重置的话沙箱会一直写生产集合。
    这是最高危的失败模式（污染真实记忆库），所以 `memquality.sandbox` 进出都调。

    顺带清掉 `_ensured`：它记的是"这个集合名已经建过了"，而沙箱退出时会
    **drop 掉自己的集合**。不清的话，同一个集合名再次进入沙箱时
    `_ensure_collection` 会以为建过了而跳过 —— 于是 mem0 懒建一个
    **不带中文 analyzer** 的表，那轮测评就静默地测了错的配置。
    （沙箱名通常带时间戳，但测试里用的是固定名，如 `memq_test_scope`。）
    """
    global _mem
    with _mem_lock, _ensure_lock:
        _mem = None
        _ensured.clear()

# 关键词救援开关（RESCUE_BY_KEYWORD）已随换 mem0 删除：它的判据是"该条进了
# 我们自己 BM25 前 3"，而融合现在发生在 mem0 内部，拿不到那份排名
# （详见 search_research 的 docstring）。
#
# `_ensure_collection` **不删** —— 它建的表带中文 analyzer，而 mem0 自己建的
# 不带。见上面那个函数的说明。


# ============================================================
# L2 长期记忆（Mem0 + Milvus）
# ============================================================

_EXTRACT_INSTRUCTIONS = """请遵守以下规则（与上面的抽取要求冲突时，以本节为准）：
1. **必须用中文输出**，不得把内容翻译成英文。
2. 必须丢弃：时效数据（日期、某点几分、今晚可见、月相、照明度、观测角度）、
   工具执行叙述（"我来搜索/正在联网/根据搜索结果"）、寒暄、与主题无关的旁支。
3. **绝不泛化**：专有名词、编号、数值、年份、量词一律原样保留 ——
   写"跨度约 13000 公里"不写"尺度很大"；写"发现于 1752 年"不写"十八世纪中叶"；
   数值要精确，"416 页"不写"约 400 页"。
4. **保持原文的确定性程度**：材料说"未解之谜/尚未证实/推测/可能/据估计"的，
   必须原样保留限定词，禁止把推测写成结论、把未知写成已知。
5. 抽的是**知识内容本身**，不是"材料介绍了什么"：写"大红斑是反气旋风暴"，
   不写"用户整理了一份大红斑报告"。
6. **条目里不要写来源、出处、"据…报道"** —— 出处是主题级的元信息，正文再写一遍是重复。
7. 同一主题下的条目宁少勿多：只保留有长期价值的结论与事实。"""


def save_research(topic: str, content: str | list[str], sources: list[str] | None = None,
                  infer: bool = True, user_id: str = USER_ID) -> int:
    """存研究结论（L2 场景块）。**返回实际写入条数。**

    2026-09-12 起改走 mem0 的 `add()`：
    - `infer=True`（默认）：mem0 用它自己的 LLM 从 `content` 里提炼条目，
      并把 `_EXTRACT_INSTRUCTIONS` 作为 custom_instructions 传下去
      （语言、时效、不泛化这几条靠它）；
    - `infer=False`：逐字存原文，不做任何 LLM 改写。**测评的 mock 分支要用它**
      —— 那条路径专门用来验证 compression_ok 抓得住"兜底存原文"。

    **长文本先 `split_text` 切分**（原版行为）：每块单独交给 mem0 提炼，
    RAG 定位更准。

    **三道保险是从 `43da9e7^`（剥离 mem0 前那一版）原样搬回来的，不是新加的**：
    重试 3 次 / 返回空则补存原文 / 写入后 flush。第一版换回 mem0 时我只搬了主调用、
    把这三道丢了 —— 其中第二道是明确的"**保证记忆不丢**"，丢了等于把兜底阉掉。

    为什么必须返回条数：调用方（`multiagent._write_items`）要打**实数**。
    历史事故：embedding 失败时那条路径静默跳过，调用方照打「已沉淀 5 条」，
    而数据库里 0 条 —— 日志在骗人，排查时完全走错方向。所以这里返回 mem0
    真正写成功的条数，而不是我们"打算写"的条数。
    """
    texts = content if isinstance(content, list) else split_text(content)
    mem = _get_memory()
    written = 0
    for raw in texts:
        text = (raw or "").strip()
        if not text:
            continue
        for attempt in range(3):  # 网络抖动重试（连接 DeepSeek/DashScope 偶发失败）
            try:
                result = mem.add(
                    text,
                    user_id=user_id,
                    metadata={"topic": topic},
                    infer=infer,
                    prompt=_EXTRACT_INSTRUCTIONS,
                )
                # 兜底：LLM 偶发返回空 memory（没提取出事实）导致 add 静默不写入时，
                # 用 infer=False 直接存原文，**保证记忆不丢**。
                # 原版无条件补存（不判断 infer）；照抄，别自作聪明加条件。
                if not (result or {}).get("results"):
                    result = mem.add(
                        text,
                        user_id=user_id,
                        metadata={"topic": topic},
                        infer=False,
                    )
                written += len((result or {}).get("results") or [])
                break  # 写入成功，跳出重试
            except Exception as exc:
                if attempt == 2:  # 3 次都失败才放弃
                    logger.warning("记忆写入失败（已重试3次）: %s", exc)
                    raise
                logger.warning("记忆写入第%d次失败，2秒后重试: %s", attempt + 1, exc)
                time.sleep(2)

    # 用 Mem0 自己的 client flush，确保写入落盘、立即可见
    # （我们自己的 store.get_client() flush 不到 Mem0 的写入管道）
    try:
        mem.vector_store.client.flush(COLLECTION)
    except Exception as exc:
        logger.warning("记忆 flush 失败（数据已写入，不影响正确性）: %s", exc)

    # 写入顺序：记忆 → 来源 → 缓存失效。**顺序决定爆炸半径**：
    # · 放在记忆之前：来源写失败会连整次记忆沉淀一起丢掉；
    # · 放在 invalidate 之后：记忆写进去了、缓存却没失效，旧 QA 答案会继续命中
    #   （那条缓存 TTL 是 7 天）。
    # 来源只是展示信息，写不进去不该影响记忆沉淀，所以单独吞异常只记日志。
    if sources:
        try:
            save_topic_sources(topic, sources)
        except Exception as exc:
            logger.warning("主题来源写入失败（记忆已存，仅来源缺失）: %s", exc)

    invalidate_qa_for_topic(topic)  # 数据更新：失效依赖该主题的 qa 缓存，避免命中旧记忆
    return written


# 注：这里曾经有个 `replace_topic()`（写新的、再按 id 删旧的），**已删除**。
# 它还原的是"剥离 mem0 那段时期"的做法，不是 mem0 时代的做法 —— 见
# multiagent._memory_updater_worker 的说明。mem0 时代更新记忆**不删任何东西**。


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """
    把长文本切成适合向量化的块（标准 RAG 切分）。

    为什么切分？
    - 长文档压成一个向量会"语义模糊"（什么都像，什么都不突出）
    - 切成小块后，每块有自己的向量，检索精度更高
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)


# 时间衰减配置
DECAY_DAYS = 30          # 超过 30 天开始衰减
DECAY_RATE = 0.02        # 每天衰减 0.98^(超天数)（约 35 天后权重降到一半）


def _age_days(created_at: str | None) -> float:
    """把 Mem0 的 created_at 字符串转成"距今多少天"。"""
    if not created_at:
        return 0.0
    try:
        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - dt).total_seconds() / 86400
    except (ValueError, TypeError):
        return 0.0


def search_research(
    query: str,
    limit: int = 5,
    include_old: bool = False,
    min_score: float = 0.75,
    user_id: str = USER_ID,
) -> list[dict]:
    """按语义相似度返回相关记忆（mem0 `search()` 取数，后处理沿用原版）。

    返回：[{"entity": {"topic","text","sources","semantic_score"}, "score"}, ...]

    **两个字段是同一个值**（都是纯语义分）—— 原版就有意如此：
    "保证调用方看哪个字段都是同一分数"，消除双分数带来的误用。
    `load_memory_node` 用 `semantic_score >= 0.7` 判断 memory_high，那是余弦阈值。

    **`min_score=0.75` 不用重标定**：mem0 的 Milvus store 在 COSINE 度量下
    直接用 `distance` 当 score（`milvus.py:195-198`，只有 L2 才做 `1/(1+d)` 转换），
    所以 `score_details.semantic_score` 与原版算的是**同一个量**。

    规则（与原版一致）：
    1. 相关度阈值：semantic_score < min_score 丢弃
    2. 时间衰减：超过 30 天，分数乘 0.98^(超出天数)
    3. 软删除：超过 30 天默认不返回（include_old=True 时返回，用于用户显式问历史）

    **与原版的两处差异**（其余逐行相同）：
    - 缓存键多带 `user_id`：同句话在不同身份下结果不同，共键会互相命中对方的记忆
      （缺陷 5，有 `test_search_cache_key_includes_user_id` 守着）；
    - `top_k=` 而非 `limit=`：原版那行被 mem0 的 `**kwargs` 静默吞掉，从未生效。

    **`RESCUE_BY_KEYWORD` 已删除**：它的判据是"该条进了我们自己的 BM25 前 3"，
    而融合现在发生在 mem0 内部、拿不到那份排名。它本来就默认关闭且从未通过实测
    （实测有把"今晚能看到什么"误捞黑洞记忆的假阳性）。
    """
    # 缓存键必须带 user_id：同一句话在不同身份下结果不同，共键会互相命中对方的记忆
    key = f"mem:{user_id}:{query}:{limit}:{include_old}:{min_score}"
    cached = cache_get(key)
    if cached is not None:
        return cached

    mem = _get_memory()
    # 3 次重试是原版就有的（网络抖动时不让问答中断）—— **别删**。
    # 唯一与原版不同的是参数名：原版写 `limit=max(limit * 3, 10)`，被 mem0 的
    # `**kwargs` 静默吞掉（v2 里叫 `top_k`），那行"超量召回"从未生效过。
    # 这里把原意落实成 `top_k=`，倍数沿用原版的 3 倍、下限 10。
    for attempt in range(3):
        try:
            hits = mem.search(
                query,
                top_k=max(limit * 3, 10),
                filters={"user_id": user_id},
                explain=True,
            )
            results = hits.get("results", []) if isinstance(hits, dict) else (hits or [])
            break
        except Exception as exc:
            if attempt == 2:  # 3 次都失败才降级，不让主流程问答中断（agent 走联网兜底）
                logger.warning("记忆检索失败（重试3次仍失败），降级为无记忆: %s", exc)
                return []
            logger.warning("记忆检索第%d次失败，2秒后重试: %s", attempt + 1, exc)
            time.sleep(2)

    out = []
    for h in results:
        if not isinstance(h, dict):
            continue
        meta = h.get("metadata") or {}
        # **统一用「纯语义分」当分数**（原版如此）：mem0 的融合分对中文不友好，
        # 与不相关的分数区分不开。`score_details.semantic_score` 是原始余弦，
        # 取不到时退回融合分兜底（降级路径）。
        semantic = (h.get("score_details") or {}).get("semantic_score", h.get("score", 0))
        if semantic < min_score:  # 相关度阈值：语义分低于阈值不相关，丢弃
            continue
        age = _age_days(h.get("created_at") or meta.get("created_at"))
        if age > DECAY_DAYS and not include_old:  # 软删除：旧记忆默认不返回
            continue
        if age > DECAY_DAYS:  # 时间衰减：旧记忆权重下降
            semantic *= (1 - DECAY_RATE) ** (age - DECAY_DAYS)
        out.append({
            "entity": {
                "topic": meta.get("topic", ""),
                "text": h.get("memory", ""),
                "sources": meta.get("sources", []),
                "semantic_score": semantic,
            },
            "score": semantic,   # 与原版一致：两个字段同一个值，调用方看哪个都对
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    result = out[:limit]
    cache_set(key, result, ttl=60)  # 短 TTL：写频繁场景下避免缓存长期过期，且不因写而全失效
    return result


def memory_count() -> int:
    """返回 Milvus 记忆库当前记录数（实际可见实体数）。

    用 query 计数而非 row_count：row_count 含删除残留（逻辑删除后未
    compaction 的实体），会滞后于真实可见数。
    """
    return store.count(store.get_client(), COLLECTION)


def _esc(v: str) -> str:
    """转义 Milvus 字符串字面量里的反斜杠与双引号。

    值来自 LLM（topic）或用户（user_id），直接插值会把表达式撑破。实测可注入：
    topic 传 `正常主题" or metadata["topic"] == "别的东西` 会生成两个 OR 分支。
    Milvus 字面量支持反斜杠转义（已实测 `\\"` 可解析）。
    """
    return (v or "").replace("\\", "\\\\").replace('"', '\\"')


def _topic_filter(topic: str) -> str:
    """按主题过滤的 Milvus 表达式。"""
    return f'metadata["topic"] == "{_esc(topic)}"'


def delete_research(topic: str) -> int:
    """删除指定主题的记忆与它的来源，返回删除条数。

    来源行要跟着删 —— 否则主题被删掉后，那份来源会留在表里成为孤儿，
    而下次有同名主题写进来时会凭空"继承"上一世的出处。
    """
    delete_topic_sources(topic)
    client = store.get_client()
    if not client.has_collection(COLLECTION):
        return 0
    return store.delete_by_expr(client, COLLECTION, _topic_filter(topic))


# ============================================================
# L3 用户画像（SQLite）
# ============================================================

def _get_profile_db() -> sqlite3.Connection:
    """获取画像库连接（user_profile 表）。"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_profile (
            user_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT,
            updated_at REAL,
            PRIMARY KEY (user_id, key)
        )
    """)
    # 兼容早期单用户表（无 user_id 列）：补列
    cols = [r[1] for r in conn.execute("PRAGMA table_info(user_profile)").fetchall()]
    if "user_id" not in cols:
        conn.execute("ALTER TABLE user_profile ADD COLUMN user_id TEXT DEFAULT 'starforge'")
    return conn


def save_profile(key: str, value: str, user_id: str = USER_ID) -> None:
    """存一条用户画像（如家乡/兴趣）。"""
    conn = _get_profile_db()
    conn.execute(
        "REPLACE INTO user_profile (user_id, key, value, updated_at) VALUES (?, ?, ?, ?)",
        (user_id, key, value, time.time()),
    )
    conn.commit()
    conn.close()


def load_profiles(user_id: str = USER_ID) -> list[dict]:
    """返回全部用户画像，如 [{"key": "家乡", "value": "武汉"}, ...]。"""
    conn = _get_profile_db()
    rows = conn.execute(
        "SELECT key, value FROM user_profile WHERE user_id = ?", (user_id,)
    ).fetchall()
    conn.close()
    return [{"key": r[0], "value": r[1]} for r in rows]


# ============================================================
# 跨会话工作记忆
# ============================================================
# 与长期记忆的分工：
#   长期记忆（Milvus）= 具体事实，**按相关性检索**，可能检索不到
#   工作记忆（本表）  = 当前状态摘要，**每轮无条件注入**，不依赖检索
#
# 补的是这个洞：会话 A 聊完木星大红斑，用户在会话 B 问"那它会消失吗"——
# 原句里没有"木星"两个字，语义检索必然命不中，而 thread 级摘要也是按会话隔离的。
# 工作记忆让新会话一开口就知道"刚才在聊什么"。

def _get_working_db() -> sqlite3.Connection:
    """工作记忆表（与 user_profile 同库，避免再多一个 db 文件）。"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS working_memory (
            user_id     TEXT PRIMARY KEY,
            summary     TEXT NOT NULL DEFAULT '',
            open_topics TEXT NOT NULL DEFAULT '[]',
            updated_at  REAL NOT NULL DEFAULT 0
        )
    """)
    return conn


def load_working_memory(user_id: str = USER_ID) -> dict:
    """读工作记忆。**任何异常都返回空值，绝不抛**——它只是上下文增强，
    坏了不该让问答中断。"""
    empty = {"summary": "", "open_topics": [], "updated_at": 0.0}
    try:
        conn = _get_working_db()
        row = conn.execute(
            "SELECT summary, open_topics, updated_at FROM working_memory WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        conn.close()
    except Exception as exc:
        logger.warning("工作记忆读取失败（降级为空）: %s", exc)
        return empty
    if not row:
        return empty
    try:
        topics = json.loads(row[1]) if row[1] else []
    except (json.JSONDecodeError, TypeError):
        topics = []
    return {
        "summary": row[0] or "",
        "open_topics": topics if isinstance(topics, list) else [],
        "updated_at": row[2] or 0.0,
    }


def save_working_memory(summary: str, open_topics: list[str], user_id: str = USER_ID) -> None:
    """覆盖式写入（每轮整体更新，不做增量）。"""
    conn = _get_working_db()
    conn.execute(
        "REPLACE INTO working_memory (user_id, summary, open_topics, updated_at) VALUES (?, ?, ?, ?)",
        (user_id, summary or "", json.dumps(open_topics or [], ensure_ascii=False), time.time()),
    )
    conn.commit()
    conn.close()


# ============================================================
# 主题级来源（SQLite）
# ============================================================
# **为什么是主题级、而不是每条记忆一份**：
#   来源来自 harvest_sources(answer) —— **整段回答**的 URL 列表。原先把它在
#   save_research 的分块循环里复制给每一条记忆，于是同一主题下 5 条事实各挂同一份
#   9 条 URL（实测 310 个挂载槽位里只有 57 个真实 URL，**81.6% 是重复**）。
#   而回答里绝大多数行标的都是「搜索结果」「APOD」这种**名字** ——
#   事实→URL 的对应关系本来就还原不出来，每条挂一份等于**假装知道，其实不知道**。
#   参考 mem0 的抽取输出（`id/text/attributed_to/linked_memory_ids`，
#   .venv/.../mem0/configs/prompts.py:918-944），它压根没有 sources 字段：
#   来源是"这一轮查了什么"，不是"这条事实出自哪一篇"。
#
# **scope 列用于评测沙箱隔离**：memquality.sandbox() 只换 memory.COLLECTION，
# 而这张表没有集合维度 —— 不隔离的话，评测 fixture 的主题（黑洞事件视界、卡尔·萨根…）
# 会以 fixture 的 URL 留在**生产库**里，而它们恰恰是真人会问的话题。
# （沙箱里已有一道 `assert load_profiles(uid) == []` 专门防这类污染，新表不能绕开它。）

def _get_topic_db() -> sqlite3.Connection:
    """主题来源表（与 user_profile / working_memory 同库，避免再多一个 db 文件）。"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS topic_sources (
            scope      TEXT NOT NULL,
            topic      TEXT NOT NULL,
            sources    TEXT NOT NULL DEFAULT '[]',
            updated_at REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (scope, topic)
        )
    """)
    return conn


def save_topic_sources(topic: str, sources: list[str], scope: str | None = None) -> None:
    """写入主题来源。

    **空列表直接返回、不写**：一次没有 URL 的回答并不构成"这个主题没有来源"的证据
    （它只是这一轮没列），清掉反而会丢掉上一轮辛苦攒下的出处。
    代价是这批新记忆与那份来源的对应关系变松 —— 由 list_by_topic 的
    `sources_stale` 如实标出来，而不是假装它覆盖了全部。
    """
    if not sources:
        return
    conn = _get_topic_db()
    try:
        conn.execute(
            "REPLACE INTO topic_sources (scope, topic, sources, updated_at) VALUES (?, ?, ?, ?)",
            (scope or COLLECTION, topic, json.dumps(sources, ensure_ascii=False), time.time()),
        )
        conn.commit()
    finally:
        conn.close()


def load_topic_sources(topic: str, scope: str | None = None) -> tuple[list[str], float]:
    """读主题来源，返回 `(sources, updated_at)`。没有则 `([], 0.0)`。

    任何异常都返回空 —— 它只是展示信息，坏了不该让主题详情打不开
    （对齐 load_working_memory 的风格）。
    """
    try:
        conn = _get_topic_db()
        row = conn.execute(
            "SELECT sources, updated_at FROM topic_sources WHERE scope = ? AND topic = ?",
            (scope or COLLECTION, topic),
        ).fetchone()
        conn.close()
    except Exception as exc:
        logger.warning("主题来源读取失败（降级为空）: %s", exc)
        return [], 0.0
    if not row:
        return [], 0.0
    try:
        srcs = json.loads(row[0]) if row[0] else []
    except (json.JSONDecodeError, TypeError):
        srcs = []
    return (srcs if isinstance(srcs, list) else []), float(row[1] or 0.0)


def delete_topic_sources(topic: str, scope: str | None = None) -> int:
    """删掉某主题的来源行（delete_research 调用）。"""
    try:
        conn = _get_topic_db()
        cur = conn.execute("DELETE FROM topic_sources WHERE scope = ? AND topic = ?",
                           (scope or COLLECTION, topic))
        conn.commit()
        n = cur.rowcount
        conn.close()
        return n
    except Exception as exc:
        logger.warning("主题来源删除失败: %s", exc)
        return 0


def purge_scope_sources(scope: str) -> int:
    """删掉某作用域下的**全部**来源行。评测沙箱 teardown 调用。

    不按 topic 逐个删：沙箱跑完时并不知道自己写过哪些主题，
    而"这个作用域不是生产"这一条就足以判定了。
    """
    try:
        conn = _get_topic_db()
        cur = conn.execute("DELETE FROM topic_sources WHERE scope = ?", (scope,))
        conn.commit()
        n = cur.rowcount
        conn.close()
        return n
    except Exception as exc:
        logger.warning("主题来源清理失败（沙箱可能残留 %s）: %s", scope, exc)
        return 0


def format_working_memory(wm: dict) -> str:
    """格式化成可注入 prompt 的文本。为空返回空串（不注入）。"""
    if not wm:
        return ""
    parts = []
    if wm.get("summary"):
        parts.append(f"之前聊到：{wm['summary']}")
    topics = [t for t in (wm.get("open_topics") or []) if t]
    if topics:
        parts.append("尚未聊完的话题：" + "、".join(topics[:6]))
    if not parts:
        return ""
    return "【跨会话工作记忆】（来自你与用户之前的会话，始终参考）\n" + "\n".join(parts)


def list_research(limit: int = 50) -> list[dict]:
    """列出记忆库全部记忆。

    正文读 `text` 字段（Milvus 的实体字段），不再读 `metadata.data`——
    后者是 mem0 时代的存储位置，迁移时已把内容同步进 `text`。
    """
    rows = store.query_rows(store.get_client(), COLLECTION, limit=limit)
    return [_row_view(r) for r in rows]


def _row_view(r: dict) -> dict:
    """把 Milvus 行拍平成列表接口用的形状。"""
    md = r.get("metadata") or {}
    return {
        "id": r.get("id", ""),
        "topic": md.get("topic", ""),
        "text": r.get("text", ""),
        "sources": md.get("sources", []),
        "created_at": md.get("created_at", ""),
    }


def list_topics() -> list[dict]:
    """列出记忆库所有主题及条数（供前端下拉框）。

    返回：[{"topic": "木星大红斑", "count": 10}, ...]，按条数降序。
    """
    rows = store.query_rows(store.get_client(), COLLECTION, limit=16384)
    counts: dict[str, int] = {}
    for r in rows:
        topic = (r.get("metadata") or {}).get("topic", "")
        counts[topic] = counts.get(topic, 0) + 1
    return [
        {"topic": t, "count": n}
        for t, n in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    ]


def _iso_to_epoch(s: str) -> float:
    """ISO 时间串 → epoch 秒。解析不了返回 0（当作"很旧"）。"""
    try:
        return datetime.fromisoformat((s or "").replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return 0.0


def _legacy_sources(rows: list[dict]) -> list[str]:
    """历史数据回退：旧记忆把来源写在了每条自己的 `metadata.sources` 里。

    取 `created_at` **最新那一行**的列表，不取并集 —— 并集会把不同世代的来源
    混成一坨（跨世代过度归因）。今天的实测数据下两者结果完全一致
    （118 个主题里 0 个存在多版本），所以选将来不会出错的那个。
    """
    best: list[str] = []
    best_at = ""
    for r in rows:
        md = r.get("metadata") or {}
        srcs = md.get("sources") or []
        if not srcs:
            continue
        at = md.get("created_at", "")
        if at >= best_at:
            best, best_at = srcs, at
    return list(best)


def list_by_topic(topic: str, limit: int = 100) -> dict:
    """指定主题下的记忆条目 + **该主题的来源一份**。

    返回 `{"memories", "sources", "sources_updated_at", "sources_stale"}`。

    两件事和以前不同：
    1. 条目上**不再带 sources**（来源上移到主题级，在调用点剥掉而不是改 `_row_view`
       —— 后者是 `list_research` 与这里共用的，改它会连带改掉 `/api/memory/list`）；
    2. 返回值从 list 变成 dict（唯一调用方是 routers/memory.py 的主题详情端点）。
    """
    rows = store.query_rows(store.get_client(), COLLECTION,
                            expr=_topic_filter(topic), limit=limit)

    memories: list[dict] = []
    newest_at = ""
    for r in rows:
        v = _row_view(r)
        v.pop("topic", None)     # 按主题查时每个条目再带一遍 topic 是冗余
        v.pop("sources", None)   # 来源已上移，条目上不再带
        if v.get("created_at", "") > newest_at:
            newest_at = v["created_at"]
        memories.append(v)

    sources, updated_at = load_topic_sources(topic)
    if sources:
        # 来源比本主题最新的一条记忆还旧 → 之后又追加过记忆，而那一轮没列出来源。
        # 不能假装它覆盖了全部事实，所以如实标出来。1 秒容差：两者由同一次写入产生，
        # created_at 在前、updated_at 在后，正常情况不会倒挂。
        stale = bool(newest_at) and _iso_to_epoch(newest_at) > updated_at + 1.0
    else:
        # 新表里没有（历史数据）→ 回退到**已经取到的这把 rows**。
        # 不回退的话，现有那些主题的来源会在界面上凭空消失 ——
        # 用户报的"来源冗余"会变成"来源没了"，那是更糟的回归。
        sources = _legacy_sources(rows)
        stale = False   # 回退来的就是这批事实自己那轮写的来源，不算历史

    return {
        "memories": memories,
        "sources": sources,
        "sources_updated_at": updated_at,
        "sources_stale": stale,
    }
