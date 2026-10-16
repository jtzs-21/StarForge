"""
长期记忆模块 —— mem0 负责写入与检索，直连 Milvus 负责管理查询。

L0 原始对话 → LangGraph conversation 字段（短期）
L1 原子事实 → mem0 `add(infer=True)` 内部 LLM 提取
L2 场景块   → Milvus 向量库（长期、跨会话），中文 analyzer + BM25 + 稠密向量
L3 用户画像 → SQLite user_profile 表（家乡/兴趣/偏好）

写入（`save_research`）与检索（`search_research`）走 mem0；列表 / 主题 / 计数 /
按主题删走 `store.py`。

与 mem0 对接的两个约定：
- 它从 `metadata["data"]` 读正文。绕过 mem0 写入时必须补这个键，否则那条记忆
  对 mem0 不可见；
- `Memory.add()` 没接线 `use_input_language`，输出语言只能靠 `add(prompt=...)` 约束。
"""

import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["MEM0_TELEMETRY"] = "false"

from mem0 import Memory
import mem0.memory.main as _mem0_main

_mem0_main.lemmatize_for_bm25 = lambda text: text

from starforge.core import store
from starforge.core.cache import _embed, cache_get, cache_set, invalidate_qa_for_topic
from starforge.core.textutil import MIN_KEEP_CHARS, prefilter_for_memory
from starforge.config import settings

logger = logging.getLogger("starforge")

DB_PATH = Path(__file__).resolve().parents[3] / "data" / "starforge_memory.db"

COLLECTION = store.COLLECTION_DEFAULT
USER_ID = settings.user_id

_mem: Memory | None = None
_mem_lock = threading.Lock()


_ensured: set[str] = set()
_ensure_lock = threading.Lock()


def _ensure_collection(client) -> None:
    """由我们建表，保证 `text` 字段带中文 analyzer（线程安全）。

    mem0 自己建的表只给 `enable_analyzer=True`、不给 `analyzer_params`，中文几乎
    不切词、BM25 恒为 0；而 `analyzer_params` 建完之后不允许修改，只能 drop 重建
    —— 所以顺序上必须先建表、再构造 mem0。

    `_ensured` 缓存已建过的集合名，避免每次写入都多一次 has_collection 往返。
    有测试守：test_get_memory_ensures_collection_before_constructing（顺序）、
    test_collection_created_with_chinese_analyzer（分词器）。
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
    if _mem is not None:
        return _mem
    with _mem_lock:
        if _mem is None:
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
            _mem.embedding_model.embed = lambda text, *_a, **_k: _embed(text)
            _mem.embedding_model.embed_batch = lambda texts, *_a, **_k: [_embed(t) for t in texts]
    return _mem


def reset_memory() -> None:
    """丢弃缓存的 Memory 实例，下次调用按当前 `COLLECTION` 重建。

    改 `COLLECTION` 之后必须调它 —— `Memory` 在构造时就把 `collection_name` 固定了。
    同时清 `_ensured`，否则同名集合再次进入时会跳过建表。
    """
    global _mem
    with _mem_lock, _ensure_lock:
        _mem = None
        _ensured.clear()



DURABLE_ONLY_RULE = """丢弃「真值会随时间改变、或只对某个具体时刻成立的陈述」。
判据是**明天再看还对不对**，不是"有没有出现日期"：
  该丢：今晚 21:37 木星升起 / 当日值日星宿为心宿 / 木星为黎明前升起天体 / 秋分后观测条件好转
  该留：2025 年《PNAS》发表祝融号研究 —— 日期是**发现时间**，事实本身不会变
        （日期应当用来**锚定**事实，而不是当作删除信号）"""

_EXTRACT_INSTRUCTIONS = f"""请遵守以下规则（与上面的抽取要求冲突时，以本节为准）：
1. **必须用中文输出**，不得把内容翻译成英文。
2. {DURABLE_ONLY_RULE}
   另外必须丢弃：工具执行叙述（"我来搜索/正在联网/根据搜索结果"）、寒暄、与主题无关的旁支。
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
    """存研究结论（L2 场景块），返回实际写入条数。

    `infer=True`（默认）：mem0 用自己的 LLM 从 `content` 提炼条目，规则见
    `_EXTRACT_INSTRUCTIONS`；`infer=False`：逐字存原文，测评的 mock 分支用它。
    长文本先 `split_text` 切分，每块单独提炼。

    三道保险：重试 3 次、提炼为空则用 `infer=False` 补存原文、写入后 flush。
    返回的是 mem0 真正写入的条数，不是"打算写"的 —— 调用方要打实数。

    **写入前先过一道行级时效闸**（`prefilter_for_memory`）。位置在这里而不是调用方，
    是因为本函数是**唯一**写向量库的入口 —— 生产路径（`memory_save` 工具）、评测路径、
    种子路径全汇聚于此，改一处全覆盖。mem0 官方也明确它自己不做服务端过滤
    （"all filtering happens in your application code before `m.add()`"），
    且写入前过滤比检索后过滤省约 90% 的 embedding token。
    """
    texts = content if isinstance(content, list) else split_text(content)
    mem = _get_memory()
    written = 0
    for raw in texts:
        text = (raw or "").strip()
        if not text:
            continue
        filtered, dropped = prefilter_for_memory(text)
        if dropped:
            logger.info("记忆沉淀：过滤掉 %d 条时效/叙述内容（%d 字 → %d 字，主题「%s」）",
                        dropped, len(text), len(filtered), topic)
        if not filtered:
            logger.info("记忆沉淀：整段都是时效数据/工具叙述（主题「%s」），不写库", topic)
            continue
        if dropped and len(filtered) < MIN_KEEP_CHARS:
            logger.info("记忆沉淀：过滤掉 %d 行时效/叙述内容后仅剩 %d 字（主题「%s」），"
                        "判定无可沉淀内容", dropped, len(filtered), topic)
            continue
        text = filtered
        for attempt in range(3):
            try:
                result = mem.add(
                    text,
                    user_id=user_id,
                    metadata={"topic": topic},
                    infer=infer,
                    prompt=_EXTRACT_INSTRUCTIONS,
                )
                if not (result or {}).get("results"):
                    result = mem.add(
                        text,
                        user_id=user_id,
                        metadata={"topic": topic},
                        infer=False,
                    )
                written += len((result or {}).get("results") or [])
                break
            except Exception as exc:
                if attempt == 2:
                    logger.warning("记忆写入失败（已重试3次）: %s", exc)
                    raise
                logger.warning("记忆写入第%d次失败，2秒后重试: %s", attempt + 1, exc)
                time.sleep(2)

    try:
        mem.vector_store.client.flush(COLLECTION)
    except Exception as exc:
        logger.warning("记忆 flush 失败（数据已写入，不影响正确性）: %s", exc)

    if sources:
        try:
            save_topic_sources(topic, sources)
        except Exception as exc:
            logger.warning("主题来源写入失败（记忆已存，仅来源缺失）: %s", exc)

    invalidate_qa_for_topic(topic)
    return written


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """把长文本切成适合向量化的块（标准 RAG 切分）。

    整篇压成一个向量会"语义模糊"（什么都像、什么都不突出）；切成小块后每块有
    自己的向量，检索精度更高。
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)


DECAY_DAYS = 30
DECAY_RATE = 0.02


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
    """按语义相似度返回相关记忆。

    返回 [{"entity": {"topic", "text", "sources", "semantic_score"}, "score"}, ...]。
    `score` 与 `semantic_score` 是同一个值（纯语义分），调用方看哪个都对。

    后处理三道：
    1. `semantic_score < min_score` 丢弃；
    2. 超过 `DECAY_DAYS` 的分数按 `(1 - DECAY_RATE) ** (超出天数)` 衰减；
    3. 超过 `DECAY_DAYS` 的默认不返回（`include_old=True` 时返回，用于用户显式问历史）。

    缓存键带 `user_id` —— 同句话在不同身份下结果不同，共键会互相命中对方的记忆。
    """
    key = f"mem:{user_id}:{query}:{limit}:{include_old}:{min_score}"
    cached = cache_get(key)
    if cached is not None:
        return cached

    mem = _get_memory()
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
            if attempt == 2:
                logger.warning("记忆检索失败（重试3次仍失败），降级为无记忆: %s", exc)
                return []
            logger.warning("记忆检索第%d次失败，2秒后重试: %s", attempt + 1, exc)
            time.sleep(2)

    out = []
    for h in results:
        if not isinstance(h, dict):
            continue
        meta = h.get("metadata") or {}
        semantic = (h.get("score_details") or {}).get("semantic_score", h.get("score", 0))
        if semantic < min_score:
            continue
        age = _age_days(h.get("created_at") or meta.get("created_at"))
        if age > DECAY_DAYS and not include_old:
            continue
        if age > DECAY_DAYS:
            semantic *= (1 - DECAY_RATE) ** (age - DECAY_DAYS)
        out.append({
            "entity": {
                "topic": meta.get("topic", ""),
                "text": h.get("memory", ""),
                "sources": meta.get("sources", []),
                "semantic_score": semantic,
            },
            "score": semantic,
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    result = out[:limit]
    cache_set(key, result, ttl=60)
    return result


def memory_count() -> int:
    """返回 Milvus 记忆库当前记录数（实际可见实体数）。

    用 query 计数而非 row_count：row_count 含删除残留（逻辑删除后未
    compaction 的实体），会滞后于真实可见数。
    """
    return store.count(store.get_client(), COLLECTION)


def _esc(v: str) -> str:
    """转义 Milvus 字符串字面量里的反斜杠与双引号。

    值来自 LLM（topic）或用户（user_id），不转义会让表达式被撑破 —— 例如
    `正常主题" or metadata["topic"] == "别的东西"` 会生成两个 OR 分支。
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


def delete_profile(key: str, user_id: str = USER_ID) -> int:
    """删掉一条用户画像，返回删除行数（0 = 这个 key 本来就不在）。

    复合主键就是 `(user_id, key)`，按 key 删天然精确 —— 不会误删同名 key 的别人。

    **不就地 catch**（与 `save_profile`/`load_profiles` 一致，也与
    `delete_topic_sources` 相反）：后者被 `delete_research` 嵌套调用，吞掉异常是为了
    不让整个主题删除半途而废；这里由端点直接调用，吞掉会把"删除失败"降级成
    `deleted=0`，与"本来就没有这条"在响应里长得一模一样，前端也就无从报错。
    异常冒到 router 层填进 `error` 字段才有意义。

    **不做墓碑**：删完之后用户再提到同一事实会被 LLM 重新提取回来，这是已知且
    接受的行为 —— 唯一的复活路径就是用户自己重提，而那本来就该重新记录。
    """
    conn = _get_profile_db()
    cur = conn.execute(
        "DELETE FROM user_profile WHERE user_id = ? AND key = ?", (user_id, key)
    )
    conn.commit()
    n = cur.rowcount
    conn.close()
    return n



def _get_topic_db() -> sqlite3.Connection:
    """主题来源表（与 user_profile 同库，避免再多一个 db 文件）。"""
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

    **空列表直接返回、不写**：一次没有 URL 的回答不构成"这个主题没有来源"的证据，
    清掉反而丢掉上一轮攒下的出处。代价是新记忆与这份来源的对应变松 —— 由
    `list_by_topic` 的 `sources_stale` 如实标出。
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
    """读主题来源，返回 `(sources, updated_at)`，没有则 `([], 0.0)`。

    任何异常都返回空：它只是展示信息，读失败不该让主题详情页打不开。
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

    不按 topic 逐个删：沙箱跑完时并不知道自己写过哪些主题。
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


def list_research(limit: int = 50) -> list[dict]:
    """列出记忆库全部记忆。

    正文读 `text` 字段（Milvus 实体字段），不读 `metadata.data`。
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
    """历史数据回退：旧记忆把来源写在每条自己的 `metadata.sources` 里。

    取 `created_at` **最新那一行**，不取并集 —— 并集会把不同世代的来源混成一坨。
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
    """指定主题下的记忆条目 + 该主题的来源一份。

    返回 `{"memories", "sources", "sources_updated_at", "sources_stale"}`。
    条目上不带 sources（来源已上移到主题级）。
    """
    rows = store.query_rows(store.get_client(), COLLECTION,
                            expr=_topic_filter(topic), limit=limit)

    memories: list[dict] = []
    newest_at = ""
    for r in rows:
        v = _row_view(r)
        v.pop("topic", None)
        v.pop("sources", None)
        if v.get("created_at", "") > newest_at:
            newest_at = v["created_at"]
        memories.append(v)

    sources, updated_at = load_topic_sources(topic)
    if sources:
        stale = bool(newest_at) and _iso_to_epoch(newest_at) > updated_at + 1.0
    else:
        sources = _legacy_sources(rows)
        stale = False

    return {
        "memories": memories,
        "sources": sources,
        "sources_updated_at": updated_at,
        "sources_stale": stale,
    }
