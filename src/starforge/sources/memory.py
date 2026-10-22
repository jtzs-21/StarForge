"""长期记忆模块 —— mem0 负责写入与检索，直连 Milvus 负责管理查询。"""

import json
import logging
import math
import os
import sqlite3
import threading
import time
from contextlib import closing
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
_mutation_lock = threading.RLock()
_profile_schema_lock = threading.Lock()
_PROFILE_SCHEMA_VERSION = 2


def _generation(scope: str) -> int:
    """读取已初始化数据库中的指定版本。"""
    with closing(_get_profile_db()) as conn:
        row = conn.execute("SELECT version FROM memory_revision WHERE scope = ?", (scope,)).fetchone()
        return int(row[0]) if row else 0


def memory_generation() -> int:
    """读取知识删除版本，供旧后台任务校验。"""
    return _generation(COLLECTION)


def memory_cache_generation() -> int:
    """读取知识写入版本，隔离变更前仍在返回的缓存结果。"""
    return _generation(COLLECTION + ":cache")


def _advance_generation(scope: str | None = None) -> None:
    """在写事务中原子推进版本，不做跨连接的先读后写。"""
    with closing(_get_profile_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""
            INSERT INTO memory_revision (scope, version) VALUES (?, 1)
            ON CONFLICT(scope) DO UPDATE SET version = version + 1
        """, (scope or COLLECTION,))



_ensured: set[str] = set()
_ensure_lock = threading.Lock()


def _ensure_collection(client) -> None:
    """由我们建表，保证 `text` 字段带中文 analyzer（线程安全）。"""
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
            if hasattr(getattr(_mem, "llm", None), "client"):
                _mem.llm.client = _mem.llm.client.with_options(
                    timeout=min(settings.llm_timeout_read, 30.0), max_retries=0,
                )
            _mem.embedding_model.embed = lambda text, *_a, **_k: _embed(text)
            _mem.embedding_model.embed_batch = lambda texts, *_a, **_k: [_embed(t) for t in texts]
    return _mem


def reset_memory() -> None:
    """丢弃缓存的 Memory 实例，下次调用按当前 `COLLECTION` 重建。"""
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
                  infer: bool = True, user_id: str = USER_ID,
                  expected_generation: int | None = None) -> int:
    """串行写入知识，删除后拒绝来自旧版本的后台任务。"""
    with _mutation_lock:
        if expected_generation is not None and expected_generation != memory_generation():
            return 0
        written = _save_research(topic, content, sources, infer, user_id)
        if written:
            _advance_generation(COLLECTION + ":cache")
        return written


def _count_events(result) -> int:
    return sum(1 for item in (result or {}).get("results", [])
               if item.get("event") in ("ADD", "UPDATE"))


def _save_research(topic: str, content: str | list[str], sources: list[str] | None = None,
                   infer: bool = True, user_id: str = USER_ID) -> int:
    """存研究结论，返回实际新增和更新条数。"""
    texts = content if isinstance(content, list) else split_text(content, chunk_size=3000, chunk_overlap=0)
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
                added = _count_events(result)
                if infer and not (result or {}).get("results"):
                    # 抽不到东西就绕过抽取，原文直接入库。b301982 曾把这段兜底删掉，
                    # 于是 mem0 抽到坏 JSON（只 logger.error 后返回空 results）时知识被
                    # 当成「重复」静默丢弃——实测「灶神星」首次提问一条都没存进去。
                    result = mem.add(text, user_id=user_id, metadata={"topic": topic}, infer=False)
                    added = _count_events(result)
                    if added:
                        logger.info("记忆沉淀：抽取无产出，已原文入库（主题「%s」，%d 字 → %d 条）",
                                    topic, len(text), added)
                    else:
                        logger.info("记忆沉淀：抽取无新增条目（主题「%s」，%d 字）——判定为重复或已存在",
                                    topic, len(text))
                elif infer and added == 0:
                    logger.info("记忆沉淀：抽取无新增条目（主题「%s」，%d 字）——判定为重复或已存在",
                                topic, len(text))
                written += added
                break
            except Exception as exc:
                if attempt == 2:
                    logger.warning("记忆写入失败（已重试3次）: %s", exc)
                    raise
                logger.warning("记忆写入第%d次失败，2秒后重试: %s", attempt + 1, exc)
                time.sleep(2)

    if sources and written:
        try:
            save_topic_sources(topic, sources)
        except Exception as exc:
            logger.warning("主题来源写入失败（记忆已存，仅来源缺失）: %s", exc)

    invalidate_qa_for_topic(topic)
    return written


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """把长文本切成适合向量化的块（标准 RAG 切分）。"""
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
    if not isinstance(created_at, str) or not created_at:
        return 0.0
    try:
        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return 0.0
    if dt.tzinfo is None:
        # 「2026-07-25」这种不带时区的值，直接和 UTC 相减会抛 TypeError，
        # 被上面的 except 吞掉后返回 0 —— 等于这类记录的时间衰减从未生效。
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400)


def search_research(
    query: str,
    limit: int = 5,
    include_old: bool = False,
    min_score: float = 0.70,
    user_id: str = USER_ID,
) -> list[dict]:
    """按语义相似度返回相关记忆。"""
    try:
        version = (memory_generation(), memory_cache_generation())
    except Exception:
        logger.warning("记忆版本不可用，本轮跳过长期记忆")
        return []
    key = f"mem:{COLLECTION}:{version}:{user_id}:{query}:{limit}:{include_old}:{min_score}"
    cached = cache_get(key)
    if cached is not None:
        return cached

    try:
        mem = _get_memory()
        hits = mem.search(
            query, top_k=max(limit * 3, 10), filters={"user_id": user_id}, explain=True,
        )
        results = hits.get("results", []) if isinstance(hits, dict) else (hits or [])
    except Exception as exc:
        logger.warning("记忆检索不可用，降级为无记忆: %s", exc)
        return []

    out = []
    for h in results:
        if not isinstance(h, dict):
            continue
        meta = h.get("metadata") or {}
        try:
            semantic = float((h.get("score_details") or {}).get("semantic_score", h.get("score", 0)))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(semantic) or semantic < min_score:
            continue
        age = _age_days(h.get("created_at") or meta.get("created_at"))
        if age > DECAY_DAYS and not include_old:
            # 超期记忆只降权、不丢弃。硬过滤会让「黑洞怎么形成」这类稳定知识永久不可见
            # （实测 25 条黑洞记忆全部被 30 天衰减挡在门外），而天文事实不会过期。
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
    for hit in result:
        entity = hit["entity"]
        if entity["topic"] and not entity["sources"]:
            entity["sources"] = load_topic_sources(entity["topic"])[0]
    cache_set(key, result, ttl=60)
    return result


def memory_count() -> int:
    """返回 Milvus 记忆库当前记录数（实际可见实体数）。"""
    return store.count(store.get_client(), COLLECTION)


def _esc(v: str) -> str:
    """转义 Milvus 字符串字面量里的反斜杠与双引号。"""
    return (v or "").replace("\\", "\\\\").replace('"', '\\"')


def _topic_filter(topic: str) -> str:
    """按主题过滤的 Milvus 表达式。"""
    return f'metadata["topic"] == "{_esc(topic)}"'


def delete_research(topic: str) -> int:
    """串行删除主题，推进版本并失效所有相关检索缓存。"""
    with _mutation_lock:
        client = store.get_client()
        deleted = (store.delete_by_expr(client, COLLECTION, _topic_filter(topic))
                   if client.has_collection(COLLECTION) else 0)
        _advance_generation()
        delete_topic_sources(topic)
        invalidate_qa_for_topic(topic)
        return deleted



def _get_profile_db() -> sqlite3.Connection:
    """串行首次建库并事务化迁移，热态连接只检查持久化版本。"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _profile_schema_lock:
        conn = sqlite3.connect(str(DB_PATH))
        try:
            if conn.execute("PRAGMA user_version").fetchone()[0] < _PROFILE_SCHEMA_VERSION:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if conn.execute("PRAGMA user_version").fetchone()[0] < _PROFILE_SCHEMA_VERSION:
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
                        conn.execute("""
                            CREATE TABLE IF NOT EXISTS profile_revision (
                                user_id TEXT PRIMARY KEY,
                                version INTEGER NOT NULL
                            )
                        """)
                        conn.execute("CREATE TABLE IF NOT EXISTS memory_revision (scope TEXT PRIMARY KEY, version INTEGER NOT NULL)")
                        conn.execute("""
                            CREATE TABLE IF NOT EXISTS topic_sources (
                                scope TEXT NOT NULL, topic TEXT NOT NULL,
                                sources TEXT NOT NULL DEFAULT '[]', updated_at REAL NOT NULL DEFAULT 0,
                                PRIMARY KEY (scope, topic)
                            )
                        """)
                        conn.execute(f"PRAGMA user_version = {_PROFILE_SCHEMA_VERSION}")
            return conn
        except BaseException:
            conn.close()
            raise


def _profile_revision(conn: sqlite3.Connection, user_id: str) -> int:
    """读取同一连接上的用户画像删除版本。"""
    row = conn.execute("SELECT version FROM profile_revision WHERE user_id = ?", (user_id,)).fetchone()
    return int(row[0]) if row else 0


def profile_generation(user_id: str = USER_ID) -> int:
    """获取用户画像删除版本，供本轮后台任务捕获。"""
    with closing(_get_profile_db()) as conn:
        return _profile_revision(conn, user_id)


def save_profile(key: str, value: str, user_id: str = USER_ID,
                 expected_revision: int | None = None) -> bool:
    """事务内校验删除版本并保存画像，拒绝旧后台任务时返回 False。"""
    with closing(_get_profile_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if expected_revision is not None and expected_revision != _profile_revision(conn, user_id):
            return False
        conn.execute(
            "REPLACE INTO user_profile (user_id, key, value, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, key, value, time.time()),
        )
        return True


def load_profiles(user_id: str = USER_ID) -> list[dict]:
    """返回全部用户画像，如 [{"key": "家乡", "value": "武汉"}, ...]。"""
    with closing(_get_profile_db()) as conn:
        rows = conn.execute(
            "SELECT key, value FROM user_profile WHERE user_id = ?", (user_id,)
        ).fetchall()
    return [{"key": r[0], "value": r[1]} for r in rows]


def delete_profile(key: str, user_id: str = USER_ID) -> int:
    """原子删除画像并推进用户版本，阻止删除前的后台任务回写。"""
    with closing(_get_profile_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            "DELETE FROM user_profile WHERE user_id = ? AND key = ?", (user_id, key)
        )
        deleted = cur.rowcount
        conn.execute("""
            INSERT INTO profile_revision (user_id, version) VALUES (?, 1)
            ON CONFLICT(user_id) DO UPDATE SET version = version + 1
        """, (user_id,))
        return deleted



def _get_topic_db() -> sqlite3.Connection:
    """复用统一的本地 schema 初始化，返回主题来源连接。"""
    return _get_profile_db()


def save_topic_sources(topic: str, sources: list[str], scope: str | None = None) -> None:
    """写入主题来源。"""
    if not sources:
        return
    with closing(_get_topic_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute("SELECT sources FROM topic_sources WHERE scope = ? AND topic = ?",
                                (scope or COLLECTION, topic)).fetchone()
        try:
            old = json.loads(existing[0]) if existing else []
        except (ValueError, TypeError):
            old = []
        combined = list(dict.fromkeys([*(old if isinstance(old, list) else []), *sources]))
        conn.execute(
            "REPLACE INTO topic_sources (scope, topic, sources, updated_at) VALUES (?, ?, ?, ?)",
            (scope or COLLECTION, topic, json.dumps(combined, ensure_ascii=False), time.time()),
        )


def load_topic_sources(topic: str, scope: str | None = None) -> tuple[list[str], float]:
    """读主题来源，返回 `(sources, updated_at)`，没有则 `([], 0.0)`。"""
    try:
        with closing(_get_topic_db()) as conn:
            row = conn.execute(
                "SELECT sources, updated_at FROM topic_sources WHERE scope = ? AND topic = ?",
                (scope or COLLECTION, topic),
            ).fetchone()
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
    """删掉某作用域下的**全部**来源行。评测沙箱 teardown 调用。"""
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
    """列出记忆库全部记忆。"""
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
    """列出记忆库所有主题及条数（供前端下拉框）。"""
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
    """历史数据回退：旧记忆把来源写在每条自己的 `metadata.sources` 里。"""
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
    """指定主题下的记忆条目 + 该主题的来源一份。"""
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
