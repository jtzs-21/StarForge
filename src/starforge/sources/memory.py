"""长期记忆模块 —— mem0 负责写入与检索，直连 Milvus 负责管理查询。"""

import contextvars
import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

os.environ["MEM0_TELEMETRY"] = "false"

from starforge.middleware.logger import traceable

from mem0 import Memory
import mem0.memory.main as _mem0_main

_mem0_main.lemmatize_for_bm25 = lambda text: text

from starforge.core import store
from starforge.core.cache import _embed, cache_get, cache_set, invalidate_qa_for_topic
from starforge.core.textutil import MIN_KEEP_CHARS, prefilter_for_memory
from starforge.sources.retrieval import RECALL_N, diversify, hybrid_recall, rerank
from starforge.config import settings

logger = logging.getLogger("starforge")

DB_PATH = Path(__file__).resolve().parents[3] / "data" / "starforge_memory.db"

COLLECTION = store.COLLECTION_DEFAULT
USER_ID = settings.user_id

_mem: Memory | None = None
_mem_lock = threading.Lock()
# 进程内锁避免线程排队时争用 SQLite；跨进程由共享库的写事务串行化。
_mutation_lock = threading.RLock()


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


# ── 知识版本：删除之后，删除前启动的后台任务不许把内容写回来 ────────────────
#
# 两个版本各管一件事，不能合并：
#   COLLECTION            删除版本 —— 每删一个主题 +1，供后台任务比对"我抓的版本还作数吗"
#   COLLECTION + ":cache" 写入版本 —— 每写进一条 +1，进检索缓存键，让旧缓存自然失效


def _revision_table(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS memory_revision (
                        scope TEXT PRIMARY KEY, version INTEGER NOT NULL)""")


def _generations() -> tuple[int, int]:
    """(删除版本, 写入版本)。

    表还没建过 = 还没推进过版本 = (0, 0)，这是正常状态。
    但**其它 SQLite 错误必须抛出去** —— 把"锁住了"读成 0 会让版本校验误判，
    合法写入被静默丢弃，比报错更难查。
    """
    conn = sqlite3.connect(str(DB_PATH), timeout=2.0)
    try:
        rows = conn.execute(
            "SELECT scope, version FROM memory_revision WHERE scope IN (?, ?)",
            (COLLECTION, COLLECTION + ":cache")).fetchall()
        versions = {str(scope): int(v) for scope, v in rows}
        return versions.get(COLLECTION, 0), versions.get(COLLECTION + ":cache", 0)
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return 0, 0
        raise
    finally:
        conn.close()


def memory_generation() -> int:
    """知识删除版本，供删除前启动的后台任务校验。"""
    return _generations()[0]


def try_memory_generation() -> int | None:
    """读取失败时返回 None，区分正常的初始删除版本 0。"""
    try:
        return memory_generation()
    except Exception:
        logger.warning("记忆删除版本不可用，跳过 QA 缓存", exc_info=True)
        return None


def memory_cache_generation() -> int:
    """知识写入版本，进检索缓存键。"""
    return _generations()[1]


def _advance_generation(scope: str | None = None) -> None:
    """在同一个事务里原子 +1，不做跨连接的先读后写。"""
    with _memory_transaction() as conn:
        _increment_generation(conn, scope or COLLECTION)


def _increment_generation(conn: sqlite3.Connection, scope: str) -> None:
    conn.execute("""INSERT INTO memory_revision (scope, version) VALUES (?, 1)
                    ON CONFLICT(scope) DO UPDATE SET version = version + 1""", (scope,))


def _recover_generation(scope: str) -> None:
    """远端操作开始后本地事务失败，尽力持久推进版本，调用者仍收到原错误。"""
    try:
        _advance_generation(scope)
    except Exception:
        logger.exception("记忆版本补偿失败（作用域 %s），需要恢复 SQLite 后重试", scope)


@contextmanager
def _memory_transaction():
    """预留共享 SQLite 的唯一写事务，覆盖版本检查、Milvus 操作及来源提交。"""
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.execute("BEGIN IMMEDIATE")
        _revision_table(conn)
        _topic_table(conn)
        yield conn
        try:
            conn.commit()
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY or not conn.in_transaction:
                raise
            # Busy readers can delay commit in rollback-journal mode. Retry the
            # same transaction while it still excludes any competing writer.
            conn.commit()
    finally:
        conn.close()


# 记忆 agent 是通过 `memory_save` 工具落库的，版本号不能让模型当参数传，
# 所以走上下文变量：worker 调 agent 前 set，工具内部读到后交给 save_research 校验。
_write_generation: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "starforge_memory_write_generation", default=None)


@contextmanager
def write_guard(generation: int | None):
    """声明「这次写入是基于哪个删除版本」。None = 不校验（评测、脚本直写）。"""
    token = _write_generation.set(generation)
    try:
        yield
    finally:
        _write_generation.reset(token)


def _stale(conn: sqlite3.Connection, expected: int | None, scope: str) -> bool:
    """这次写入是否已经过期 —— 捕获版本之后主题被删过。"""
    if expected is None:
        return False
    row = conn.execute("SELECT version FROM memory_revision WHERE scope = ?", (scope,)).fetchone()
    return expected != (int(row[0]) if row else 0)


@traceable("memory.save", run_type="tool")
def save_research(topic: str, content: str | list[str], sources: list[str] | None = None,
                  infer: bool = True, user_id: str = USER_ID,
                  expected_generation: int | None = None) -> int:
    """存研究结论，返回实际写入条数。

    返回 0 有两种含义：没有可沉淀内容，或版本不符（主题已被删除）而放弃。
    `expected_generation` 缺省时取 `write_guard` 里的版本。
    """
    if expected_generation is None:
        expected_generation = _write_generation.get()
    with _mutation_lock:
        failure = None
        attempted = False
        committed = False
        try:
            with _memory_transaction() as conn:
                if _stale(conn, expected_generation, COLLECTION):
                    logger.info("记忆沉淀放弃：删除版本已变化（主题「%s」）", topic)
                    return 0
                # 提前验证缓存版本可写。远端写入异常时保留推进，覆盖可能的部分写入。
                conn.execute("SAVEPOINT cache_update")
                _increment_generation(conn, COLLECTION + ":cache")
                attempted = True
                try:
                    written = _save_research(topic, content, infer, user_id)
                except Exception as exc:
                    failure = exc
                else:
                    if not written:
                        conn.execute("ROLLBACK TO cache_update")
                    if sources:
                        try:
                            _merge_topic_sources(conn, topic, sources, COLLECTION)
                        except Exception:
                            logger.warning("主题来源写入失败（记忆已存，仅来源缺失）", exc_info=True)
                conn.execute("RELEASE cache_update")
            committed = True
            if failure is not None:
                raise failure
            return written
        except Exception:
            if attempted and not committed:
                _recover_generation(COLLECTION + ":cache")
                logger.warning("记忆写入后的 SQLite 事务未完成，Milvus 数据可能已变更（主题「%s」）", topic)
            logger.exception("记忆保存未完成（主题「%s」）", topic)
            raise
        finally:
            if attempted:
                invalidate_qa_for_topic(topic)


def _save_research(topic: str, content: str | list[str], infer: bool = True,
                   user_id: str = USER_ID) -> int:
    """存研究结论（L2 场景块），返回实际写入条数。"""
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
        # 「2026-07-25」这种不带时区的值，与 aware 的 now 相减会抛 TypeError，
        # 被上面的 except 吞掉后返回 0 —— 这条记录的时间衰减从此从未生效。
        # 按 UTC 解释（mem0 写的就是 UTC），而不是丢掉这条事实。
        dt = dt.replace(tzinfo=timezone.utc)
    # 时钟漂移/上游写错会造出"未来"的时间，负天数会让衰减判定失效，钳到 0。
    return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400)


@traceable("memory.search", run_type="retriever")
def search_research(
    query: str,
    limit: int = 10,
    include_old: bool = False,
    min_score: float = 0.75,
    user_id: str = USER_ID,
) -> list[dict]:
    """按语义相似度返回相关记忆。"""
    try:
        deleted_gen, cache_gen = _generations()
    except Exception:
        # 读不到版本就不知道缓存里那批结果属于哪一代，宁可不给记忆也不给过期的
        logger.warning("记忆版本不可用，本轮跳过长期记忆", exc_info=True)
        return []
    # 旧键可能在当前删除版本下缓存了 Bounded 读返回的旧条目。
    key = (f"mem:strong:{COLLECTION}:{deleted_gen}:{cache_gen}:{user_id}:"
           f"{query}:{limit}:{include_old}:{min_score}")
    cached = cache_get(key)
    if cached is not None:
        return cached

    # 混合召回：稠密 + BM25，RRF 融合（移植自 FastAPI_in_LangChain 的检索管线）。
    # 纯向量对精确术语不敏感（「GRS 风速 680」会把"风速与垂直变化"那条漏掉），
    # BM25 正好补这一块；两路名次用 RRF 合成，不依赖分数尺度。
    try:
        candidates = hybrid_recall(query, user_id=user_id,
                                   recall_n=max(limit * 4, RECALL_N))
    except Exception:
        # 绝不能把检索异常抛进问答路径：降级为"无记忆"比整轮失败好
        logger.warning("记忆检索失败，降级为无记忆", exc_info=True)
        return []

    # 先重排：它会把"词面命中但其实不相关"的噪音切掉，所以**重排过的行不再过余弦闸**
    # （否则 BM25 召回的精确词条目会被 0.75 的余弦门槛误杀，等于白加一路召回）。
    candidates = rerank(query, candidates)

    out = []
    for hit in candidates:
        cosine = hit.get("cosine")
        if hit.get("rerank_score") is not None:
            semantic = cosine                      # 相关性交给重排，余弦只留作记忆闸的输入
        elif cosine is None:
            # 纯词面命中（稠密通道没进）：源项目也是**照样送进 rerank**，由阈值切噪音
            # —— 不在这里按名次硬砍（那是我自作主张加的，源项目没有）。
            semantic = None
        else:
            if cosine < min_score:
                continue
            semantic = cosine
        age = _age_days(hit.get("created_at"))
        if age > DECAY_DAYS and not include_old:
            continue
        if age > DECAY_DAYS and semantic is not None:
            semantic *= (1 - DECAY_RATE) ** (age - DECAY_DAYS)
        out.append({
            "entity": {
                "topic": hit.get("topic", ""),
                "text": hit.get("text", ""),
                "sources": (hit.get("metadata") or {}).get("sources", []),
                "semantic_score": semantic,
            },
            "score": semantic if semantic is not None else 0.0,
            "rank_score": hit.get("rank_score", 0.0),
        })

    # 顺序：重排序 → 同一主题限条数 → 取前 limit
    out = diversify(out)
    result = out[:limit]
    for hit in result:
        entity = hit["entity"]
        # 新记忆的 sources 是主题级的（每条 metadata 里没有这个键），
        # 在这里按主题补一份；老数据本来就有，不覆盖。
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
    """删除指定主题的记忆与它的来源，返回删除条数。

    先在事务内准备版本和来源删除，Milvus 确认后才提交 SQLite。
    Milvus 失败时保留来源，但仍推进版本，因为远端可能部分成功。
    """
    with _mutation_lock:
        attempted = False
        failure = None
        committed = False
        try:
            with _memory_transaction() as conn:
                _increment_generation(conn, COLLECTION)
                conn.execute("SAVEPOINT delete_sources")
                conn.execute("DELETE FROM topic_sources WHERE scope = ? AND topic = ?",
                             (COLLECTION, topic))
                attempted = True
                try:
                    client = store.get_client()
                    deleted = (store.delete_by_expr(client, COLLECTION, _topic_filter(topic))
                               if client.has_collection(COLLECTION) else 0)
                except Exception as exc:
                    conn.execute("ROLLBACK TO delete_sources")
                    failure = exc
                conn.execute("RELEASE delete_sources")
            committed = True
            if failure is not None:
                raise failure
            return deleted
        except Exception:
            if attempted and not committed:
                _recover_generation(COLLECTION)
                logger.warning("记忆删除后的 SQLite 事务未完成，Milvus 数据可能已变更。需重试删除或核对两端（主题「%s」）", topic)
            logger.exception("记忆删除未完成（请重试，主题「%s」）", topic)
            raise
        finally:
            if attempted:
                invalidate_qa_for_topic(topic)



@contextmanager
def _profile_transaction():
    """画像迁移、校验和写入都在取得共享 SQLite 写锁后执行。"""
    with closing(sqlite3.connect(str(DB_PATH))) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        columns = conn.execute("PRAGMA table_info(user_profile)").fetchall()
        if not columns:
            _profile_table(conn)
        elif _profile_primary_key(columns) != ["user_id", "key"]:
            conn.execute("ALTER TABLE user_profile RENAME TO user_profile_legacy")
            _profile_table(conn)
            scope = ("COALESCE(user_id, 'starforge')" if any(r[1] == "user_id" for r in columns)
                     else "'starforge'")
            conn.execute(f"""INSERT INTO user_profile (user_id, key, value, updated_at)
                             SELECT {scope}, key, value, updated_at FROM user_profile_legacy""")
            conn.execute("DROP TABLE user_profile_legacy")
        conn.execute("""CREATE TABLE IF NOT EXISTS profile_revision (
                            user_id TEXT NOT NULL PRIMARY KEY, version INTEGER NOT NULL)""")
        yield conn


def _profile_primary_key(columns: list[tuple]) -> list[str]:
    return [r[1] for r in sorted(columns, key=lambda r: r[5]) if r[5]]


def _profile_table(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS user_profile (
                        user_id TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT,
                        updated_at REAL,
                        PRIMARY KEY (user_id, key))""")


def _open_profile_reader() -> sqlite3.Connection | None:
    path = DB_PATH.resolve()
    try:
        path.stat()
    except FileNotFoundError:
        return None
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0)


def _profile_revision(conn: sqlite3.Connection, user_id: str) -> int:
    row = conn.execute("SELECT version FROM profile_revision WHERE user_id = ?", (user_id,)).fetchone()
    return int(row[0]) if row else 0


def profile_generation(user_id: str) -> int:
    """读取用户画像删除版本，未初始化的库为 0。"""
    reader = _open_profile_reader()
    if reader is None:
        return 0
    with closing(reader) as conn:
        conn.execute("BEGIN")
        if not conn.execute("PRAGMA table_info(profile_revision)").fetchall():
            return 0
        return _profile_revision(conn, user_id)


def save_profile(key: str, value: str, user_id: str = USER_ID) -> None:
    """存一条用户画像（如家乡/兴趣）。"""
    save_profiles([(key, value)], user_id=user_id)


def save_profiles(fields: list[tuple[str, str]], user_id: str = USER_ID, *,
                  expected_revision: int | None = None) -> None:
    """同一轮的画像字段在一个事务中提交。"""
    if not fields:
        return
    with _profile_transaction() as conn:
        if expected_revision is not None and _profile_revision(conn, user_id) != expected_revision:
            return
        updated_at = time.time()
        conn.executemany(
            "REPLACE INTO user_profile (user_id, key, value, updated_at) VALUES (?, ?, ?, ?)",
            [(user_id, key, value, updated_at) for key, value in fields],
        )


def load_profiles(user_id: str = USER_ID) -> list[dict]:
    """以只读快照兼容历史表，遇到 SQLite 锁冲突立即返回异常。"""
    reader = _open_profile_reader()
    if reader is None:
        return []
    with closing(reader) as conn:
        conn.execute("BEGIN")  # 表结构与数据同一快照，避免读到迁移前后的混合状态。
        columns = conn.execute("PRAGMA table_info(user_profile)").fetchall()
        if not columns:
            return []
        if _profile_primary_key(columns) == ["user_id", "key"]:
            rows = conn.execute("SELECT key, value FROM user_profile WHERE user_id = ?", (user_id,)).fetchall()
        elif any(row[1] == "user_id" for row in columns):
            rows = conn.execute("SELECT key, value FROM user_profile WHERE COALESCE(user_id, 'starforge') = ?",
                                (user_id,)).fetchall()
        elif user_id == "starforge":
            rows = conn.execute("SELECT key, value FROM user_profile").fetchall()
        else:
            return []
    return [{"key": r[0], "value": r[1]} for r in rows]


def delete_profile(key: str, user_id: str = USER_ID) -> int:
    """删掉一条用户画像，返回删除行数（0 = 这个 key 本来就不在）。"""
    with _profile_transaction() as conn:
        deleted = conn.execute("DELETE FROM user_profile WHERE user_id = ? AND key = ?", (user_id, key)).rowcount
        # 即使当前没有该字段，也禁止先前轮次排队中的画像恢复它。
        conn.execute("""INSERT INTO profile_revision (user_id, version) VALUES (?, 1)
                        ON CONFLICT(user_id) DO UPDATE SET version = version + 1""", (user_id,))
        return deleted



def _get_topic_db() -> sqlite3.Connection:
    """主题来源表（与 user_profile 同库，避免再多一个 db 文件）。"""
    conn = sqlite3.connect(str(DB_PATH))
    try:
        _topic_table(conn)
        return conn
    except BaseException:
        conn.close()
        raise


def _topic_table(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS topic_sources (
            scope      TEXT NOT NULL,
            topic      TEXT NOT NULL,
            sources    TEXT NOT NULL DEFAULT '[]',
            updated_at REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (scope, topic)
        )
    """)


def save_topic_sources(topic: str, sources: list[str], scope: str | None = None,
                       expected_generation: int | None = None) -> None:
    """累积写入主题来源：旧的 + 新的去重，不整表覆盖。

    覆盖的代价：同一主题第二轮回答只列了 3 个 URL，第一轮那 9 个就永远丢了。
    空列表直接返回 —— 一次没列 URL 的回答不构成"这个主题没有来源"的证据。
    """
    if not sources:
        return
    if expected_generation is None:
        expected_generation = _write_generation.get()
    scope = scope or COLLECTION
    with _memory_transaction() as conn:
        if _stale(conn, expected_generation, scope):
            logger.info("主题来源放弃写入：删除版本已变化（主题「%s」）", topic)
            return
        _merge_topic_sources(conn, topic, sources, scope)


def _merge_topic_sources(conn: sqlite3.Connection, topic: str, sources: list[str], scope: str) -> None:
    row = conn.execute(
        "SELECT sources FROM topic_sources WHERE scope = ? AND topic = ?",
        (scope, topic)).fetchone()
    try:
        old = json.loads(row[0]) if row else []
    except (ValueError, TypeError):
        old = []
    combined = list(dict.fromkeys([*(old if isinstance(old, list) else []), *sources]))
    conn.execute(
        "REPLACE INTO topic_sources (scope, topic, sources, updated_at) VALUES (?, ?, ?, ?)",
        (scope, topic, json.dumps(combined, ensure_ascii=False), time.time()),
    )


def load_topic_sources(topic: str, scope: str | None = None) -> tuple[list[str], float]:
    """读主题来源，返回 `(sources, updated_at)`，没有则 `([], 0.0)`。"""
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
