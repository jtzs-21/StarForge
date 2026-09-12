"""
长期记忆模块 —— 直连 Milvus 的分层记忆系统（已剥离 Mem0）

设计思路（ L0-L3 语义金字塔）：
  L0 原始对话   → LangGraph conversation 字段（短期）
  L1 原子事实   → starforge.extraction 提炼（规则前置 + 保守 LLM + quote 校验）
  L2 场景块     → Milvus 向量库（长期，跨会话），中文 BM25 + 语义双路 RRF 检索
  L3 用户画像   → SQLite user_profile 表（家乡/兴趣/偏好）

存储结构：
  - Milvus collection "starforge_memory"：由 starforge.store 管理
    （中文 analyzer + BM25 稀疏向量 + 1024 维稠密向量）
  - SQLite starforge_memory.db：user_profile 表存用户画像

**为什么不再用 Mem0**：见 starforge/store.py 顶部。简言之——它的提取提示词硬编码
"每条都要捕获"（导致中文被翻成英文）、它的英文词形还原会破坏写入的中文文本
（实测 142 条里 46 条被破坏），它的 `limit=` 参数被静默吞掉。
"""

import json
import logging
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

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

# 关键词救援开关：**默认关闭，且需要实测才能打开**。
#
# 打开后，BM25 前 3 命中的记忆即使余弦低于 min_score 也会被放行——目的是捞回
# 那些"字面命中但语义距离远"的专有名词查询。但实测有反例：
#   「今晚能看到什么」把一条黑洞记忆捞了进来（BM25 命中的是"看到"这个常用词），
#   而这条查询的正确答案其实是"没有相关记忆"——救援凭空造出了相关性。
#
# 所以它不是"免费的召回提升"，而是一个有明确假阳性的权衡。要打开必须先做
# 量化对比（见 src/starforge/eval/mem_run.py），不能凭感觉。
RESCUE_BY_KEYWORD = False

# 已确认存在的集合名。每次写入都调 has_collection 要多一次网络往返，
# 缓存下来；沙箱换了集合名会走新的 key，不会误判。
_ensured: set[str] = set()
_ensure_lock = threading.Lock()


def _ensure_collection(client) -> None:
    """首次写入前按需建集合（线程安全）。"""
    if COLLECTION in _ensured:
        return
    with _ensure_lock:
        if COLLECTION not in _ensured:
            store.create_collection(client, COLLECTION)
            _ensured.add(COLLECTION)




# ============================================================
# L2 长期记忆（Mem0 + Milvus）
# ============================================================

def save_research(topic: str, content: str | list[str], sources: list[str] | None = None,
                  user_id: str = USER_ID) -> int:
    """存研究结论（L2 场景块）。**返回实际写入条数。**

    为什么必须返回条数：embedding 失败时这里只记 warning 后跳过该块，**调用方无从得知
    丢了几条**。实测（2026-09-12 太阳耀斑那次）5 块全部因连接失败未写入，而调用方
    照打「已沉淀 5 条」—— 日志在骗人，数据库里 0 条。返回实数是让调用方能说实话。

    content 为长字符串时先切分，每块一条记忆（RAG 定位更准）。

    写入是**逐字存原文**：提炼已在 starforge.extraction 里做过，这里不再做任何
    LLM 改写。文本原样进 `text` 字段，由 Milvus 服务端的中文 analyzer 建索引——
    不再经过任何一层英文词形还原（那正是旧实现把中文存坏的环节）。
    """
    texts = content if isinstance(content, list) else split_text(content)
    client = store.get_client()
    _ensure_collection(client)

    rows, failed = [], 0
    for raw in texts:
        text = (raw or "").strip()
        if not text:
            continue
        try:
            vec = store.embed(text)
        except Exception as exc:
            failed += 1
            logger.warning("记忆片段 embedding 失败，跳过: %s", exc)
            continue
        rows.append({
            "id": store.new_id(),
            "text": text,
            "vectors": vec,
            "metadata": {
                "topic": topic,
                "user_id": user_id,
                # 记忆自身的创建时间：时间衰减与 30 天软删除都依赖它
                "created_at": datetime.now(timezone.utc).isoformat(),
                # ⚠️ **这里不再写 sources**。来源是主题级的，存在 topic_sources 表里
                # （见文件上方"主题级来源"那段）。历史上在这里写，导致同一个主题下
                # 每条记忆都挂同一份 URL —— 实测 81.6% 的挂载是重复的。
            },
        })

    if rows:
        store.insert_rows(client, COLLECTION, rows)
    if failed:
        # 部分失败不抛异常（一块存不进去不该让整次沉淀失败），但要让人看得见
        logger.warning("本次沉淀有 %d 块因 embedding 失败未写入", failed)

    # 写入顺序：Milvus → 来源 → 缓存失效。**顺序决定爆炸半径**：
    # · 放在 Milvus 之前：来源写失败会连整次记忆沉淀一起丢掉；
    # · 放在 invalidate 之后：记忆写进去了、缓存却没失效，旧 QA 答案会继续命中
    #   （那条缓存 TTL 是 7 天）。
    # 来源只是展示信息，写不进去不该影响记忆沉淀，所以单独吞异常只记日志。
    if sources:
        try:
            save_topic_sources(topic, sources)
        except Exception as exc:
            logger.warning("主题来源写入失败（记忆已存，仅来源缺失）: %s", exc)

    invalidate_qa_for_topic(topic)  # 数据更新：失效依赖该主题的 qa 缓存，避免命中旧记忆
    return len(rows)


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
    """语义 + 中文 BM25 双路召回，RRF 按排名融合。

    返回：[{"entity": {"topic","text","sources","semantic_score"}, "score": RRF}, ...]

    **两个分数是不同语义，不能混用**：
    - `entity.semantic_score` 是**原始余弦相似度**（0~1）。`load_memory_node` 用
      `semantic_score >= 0.7` 判断 memory_high，那是余弦语义的阈值；
    - `score` 是 RRF 融合值（约 1/61 起），只用于排序。

    为什么用 RRF 而不是加权求和：两路分数量纲完全不同（余弦 0~1，中文 BM25 可达 10+），
    加权必须先归一化，而归一化正是旧实现翻车的地方。RRF 只看**排名**，绕开这个问题。

    规则（与原实现一致，未放宽）：
    1. 相关度阈值：semantic_score < min_score 丢弃，**除非**该条进了 BM25 前 3
       （关键词精确命中前 3 说明查询词确实出现在这条记忆里，属于强相关信号）
    2. 时间衰减：超过 30 天，分数乘 0.98^(超出天数)
    3. 软删除：超过 30 天默认不返回（include_old=True 时返回，用于用户显式问历史）
    """
    # 缓存键必须带 user_id：同一句话在不同身份下结果不同，共键会互相命中对方的记忆
    key = f"mem:{user_id}:{query}:{limit}:{include_old}:{min_score}"
    cached = cache_get(key)
    if cached is not None:
        return cached

    client = store.get_client()
    if not client.has_collection(COLLECTION):
        return []
    try:
        vec = store.embed(query)
    except Exception as exc:  # embedding 挂了不该让问答中断（agent 会走联网兜底）
        logger.warning("记忆检索 embedding 失败，降级为无记忆: %s", exc)
        return []

    wide = max(limit * 4, 20)
    expr = _user_filter(user_id)
    try:
        dense = store.search_dense(client, COLLECTION, vec, wide, expr)
    except Exception as exc:
        logger.warning("记忆检索失败，降级为无记忆: %s", exc)
        return []
    try:
        sparse = store.search_sparse(client, COLLECTION, query, wide, expr)
    except Exception as exc:
        # BM25 不可用（分词器异常/版本差异）时退化为纯语义——绝不退化为零召回
        logger.warning("BM25 检索不可用，本次退化为纯语义: %s", exc)
        sparse = []

    # RRF 融合：score = Σ 1/(k + rank + 1)
    rrf_k, rrf, cosine, entity = 60, {}, {}, {}
    for rank, h in enumerate(dense):
        mid = h["id"]
        rrf[mid] = rrf.get(mid, 0.0) + 1.0 / (rrf_k + rank + 1)
        cosine[mid] = float(h.get("distance") or 0.0)
        entity[mid] = h.get("entity") or {}
    for rank, h in enumerate(sparse):
        mid = h["id"]
        rrf[mid] = rrf.get(mid, 0.0) + 1.0 / (rrf_k + rank + 1)
        cosine.setdefault(mid, 0.0)          # 纯关键词命中：没有余弦，记 0
        entity.setdefault(mid, h.get("entity") or {})
    kw_top3 = {h["id"] for h in sparse[:3]}

    out = []
    for mid, rrf_score in rrf.items():
        ent = entity.get(mid) or {}
        meta = ent.get("metadata") or {}
        semantic = cosine.get(mid, 0.0)
        rescued = RESCUE_BY_KEYWORD and mid in kw_top3 and semantic < min_score
        if semantic < min_score and not rescued:
            continue
        if rescued:
            # 可见性：这条是靠关键词捞回来的，不是靠语义。留痕以便评估收益
            logger.info("[memory] 关键词命中救回低语义分记忆（cos=%.3f）: %s",
                        semantic, (ent.get("text") or "")[:30])
        age = _age_days(meta.get("created_at"))
        if age > DECAY_DAYS and not include_old:  # 软删除：旧记忆默认不返回
            continue
        decay = (1 - DECAY_RATE) ** (age - DECAY_DAYS) if age > DECAY_DAYS else 1.0
        out.append({
            "entity": {
                "topic": meta.get("topic", ""),
                "text": ent.get("text", ""),
                "sources": meta.get("sources", []),
                "semantic_score": semantic * decay,
            },
            "score": rrf_score * decay,       # 排序用 RRF；衰减对两者同时生效保持一致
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


def _user_filter(user_id: str) -> str:
    """按身份过滤的 Milvus 表达式。"""
    return f'metadata["user_id"] == "{_esc(user_id)}"'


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
# RAG 切分（长文档分块）
# ============================================================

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
