"""记忆检索：稠密 + BM25 稀疏双路召回，RRF 融合，去重与主题多样化。

- **保留**：双路召回 + RRF 融合、跨路去重、同一主题限条数（diversify）
- **可选**：重排（原项目用百炼 `qwen3-vl-rerank`）。本仓库没装 `dashscope`，
  所以做成可插拔：没装就跳过，装了再打开 `MEMORY_RERANK=on`
- **不用**：HyDE / step-back / 关键词改写 —— 它们都要多一次 LLM 调用，而这套检索
  跑在首字之前（记忆加载与安全门并行），加一次模型往返就是直接拖慢 TTFT。
  查询扩展由 `_split_queries` 的确定性多路拆分承担，零延迟。

为什么要 BM25：向量检索对**精确术语**不敏感。实测「GRS 风速 680」纯向量召回的是
"GRS 的尺寸/未解之谜"，而 BM25 能直接抓到"风速与垂直变化：…边界平均风速"那一条。
"""

import logging
import threading
import time

import httpx
from pymilvus import AnnSearchRequest, RRFRanker

from starforge.core import store
from starforge.core.cache import _embed

logger = logging.getLogger("starforge")

# RRF 的 k：标准经验值 60（压低名次靠后者的贡献）。
RRF_K = 60
# 每路召回多少条候选：太小 BM25 的长尾进不来，太大 RRF 会被噪声稀释。
RECALL_N = 20
# 同一主题最多进几条：一个 136 条的大主题会把别的话题挤出去。
MAX_PER_TOPIC = 4

_DENSE_PARAMS = {"metric_type": "COSINE", "params": {"ef": 64}}
_SPARSE_PARAMS = {"metric_type": "BM25"}
_OUTPUT_FIELDS = ["text", "metadata"]


def _esc(value: str) -> str:
    """转义 Milvus 字符串字面量里的反斜杠与双引号。"""
    return (value or "").replace("\\", "\\\\").replace('"', '\\"')


def _user_expr(user_id: str) -> str | None:
    """按用户过滤的表达式。`user_id` 在 metadata 里（mem0 的写法）。"""
    return f'metadata["user_id"] == "{_esc(user_id)}"' if user_id else None


def _search(client, method: str = "search", **kwargs):
    """带重试的 Milvus 检索：抖动时重试 3 次再放弃（`sleep` 可被测试替换）。

    `method` 是客户端上的方法名（`search` / `hybrid_search`）—— 混合检索走的是
    `hybrid_search`，不是 `search`。
    """
    last: Exception | None = None
    for attempt in range(3):
        try:
            return getattr(client, method)(**kwargs)
        except Exception as exc:      # noqa: BLE001 —— 就是要把各种客户端异常都兜住
            last = exc
            if attempt < 2:
                logger.warning("[retrieval] 检索第 %d 次失败：%s", attempt + 1, exc)
                time.sleep(2)
    raise last


def _row(hit: dict) -> dict:
    """Milvus 命中 → 统一的候选结构。"""
    entity = hit.get("entity", hit) or {}
    meta = entity.get("metadata") or {}
    return {
        "id": str(entity.get("id") or hit.get("id") or ""),
        "text": entity.get("text") or "",
        "topic": meta.get("topic", ""),
        "created_at": meta.get("created_at", ""),
        "metadata": meta,
        "cosine": None,
        "rank_score": 0.0,
    }


def _cosine_scores(query_vector: list[float], limit: int, *,
                   client=None, expr: str | None = None) -> dict[str, float]:
    """单独跑一次稠密检索，返回 `{id: 余弦相似度}`。

    为什么必须单独跑一次：`hybrid_search` 的 distance 是 **RRF 融合分**，不是余弦
    （照搬源项目 `embkb/retrieval/vectorstore.py::_cosine_scores` 的做法）。
    查不到的候选**不记 0** —— 0 会被当成"极不相关"误杀，应该记 None（纯词面命中）。
    """
    client = client or store.get_client()
    try:
        res = _search(
            client,
            collection_name=store.COLLECTION_DEFAULT,
            data=[query_vector], anns_field="vectors", search_params=_DENSE_PARAMS,
            limit=limit, filter=expr, output_fields=["text"],
        )
    except Exception:
        logger.warning("[retrieval] 余弦分查询失败，相关条目按纯词面命中处理", exc_info=True)
        return {}
    return {
        str(h.get("id") or ""): float(h.get("distance") or 0.0)
        for h in (res[0] if res else [])
    }


def hybrid_recall(query: str, *, user_id: str,
                  recall_n: int = RECALL_N) -> list[dict]:
    """Milvus 原生混合检索：稠密 + BM25 稀疏两路，**服务端 RRF 融合**。

    （照搬源项目 `embkb/retrieval/vectorstore.py::_hybrid_recall` 的形状：
    `client.hybrid_search` + `AnnSearchRequest` × 2 + `RRFRanker(RRF_K)`。）

    返回按融合序排列的候选；`cosine` 只在稠密通道也命中时才有值
    （纯关键词命中记 None，**不记 0** —— 0 会被当成"极不相关"误杀）。
    """
    query = (query or "").strip()
    if not query:
        return []
    try:
        vector = _embed(query)
    except Exception:
        logger.warning("[retrieval] 嵌入失败，退回纯关键词检索", exc_info=True)
        vector = None

    client = store.get_client()
    expr = _user_expr(user_id)

    if vector is not None:
        try:
            # pymilvus 2.5 的 `hybrid_search` **没有顶层 filter**，expr 要放进每个
            # AnnSearchRequest（这个坑实测踩过）。
            res = _search(
                client,
                "hybrid_search",
                collection_name=store.COLLECTION_DEFAULT,
                reqs=[
                    AnnSearchRequest(
                        data=[vector], anns_field="vectors",
                        param=_DENSE_PARAMS, limit=recall_n, expr=expr,
                    ),
                    AnnSearchRequest(
                        data=[query], anns_field="sparse",
                        param=_SPARSE_PARAMS, limit=recall_n, expr=expr,
                    ),
                ],
                ranker=RRFRanker(RRF_K),
                limit=recall_n,
                output_fields=_OUTPUT_FIELDS,
            )
            rows = [_row(h) for h in (res[0] if res else [])]
            rows = [r for r in rows if r["id"] and r["text"]]
            if rows:
                cosine_of = _cosine_scores(vector, recall_n, client=client, expr=expr)
                for rank, row in enumerate(rows, start=1):
                    row["cosine"] = cosine_of.get(row["id"])
                    # 融合序：hybrid_search 返回的就是 RRF 序，这里只把它显式化，
                    # 供调用方在"重排不可用"时兜底排序。
                    row["rank_score"] = 1.0 / (RRF_K + rank)
                return rows
        except Exception:
            logger.warning("[retrieval] 混合检索失败，退回纯 BM25", exc_info=True)

    # 稠密不可用（没嵌入 / hybrid_search 挂了）：退回纯关键词
    try:
        res = _search(
            client,
            collection_name=store.COLLECTION_DEFAULT,
            data=[query], anns_field="sparse", search_params=_SPARSE_PARAMS,
            limit=recall_n, filter=expr, output_fields=_OUTPUT_FIELDS,
        )
    except Exception:
        logger.warning("[retrieval] BM25 也失败，本次召回为空", exc_info=True)
        return []
    out = []
    for rank, h in enumerate(res[0] if res else [], start=1):
        row = _row(h)
        if row["id"] and row["text"]:
            row["rank_score"] = 1.0 / (RRF_K + rank)
            out.append(row)
    return out


def diversify(rows: list[dict], max_per_topic: int = MAX_PER_TOPIC) -> list[dict]:
    """同一主题最多留几条 —— 大主题否则会把别的话题整个挤掉。"""
    seen: dict[str, int] = {}
    out: list[dict] = []
    for row in rows:
        topic = row.get("topic") or ""
        if topic:
            used = seen.get(topic, 0)
            if used >= max_per_topic:
                continue
            seen[topic] = used + 1
        out.append(row)
    return out


# ── 重排（原项目用百炼 qwen3-vl-rerank）────────────────────────────────
# 为什么必须有这一段：混合召回会带进纯词面命中的噪音（问"大红斑是什么"能召回
# "大红斑与费米悖论共享同一种认知结构"）。源项目靠**重排 + 阈值**切掉它们，
# 只搬召回不搬重排，结果会比原来的纯向量更差（实测过）。
# 这里用 httpx 直连，不引入 dashscope 依赖；任何失败都退回 RRF 顺序，不影响可用性。

RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
RERANK_MODEL = "qwen3-vl-rerank"

# 共用一个带 keep-alive 的连接池：`httpx.post` 每次都新建连接，光 TLS 握手就要几百毫秒，
# 而这段跑在首字之前。客户端本身线程安全，多路检索并发调用没问题。
_rerank_client: httpx.Client | None = None
_rerank_lock = threading.Lock()


def _client() -> httpx.Client:
    global _rerank_client
    if _rerank_client is None:
        with _rerank_lock:
            if _rerank_client is None:
                _rerank_client = httpx.Client(
                    timeout=12,
                    limits=httpx.Limits(max_keepalive_connections=8,
                                         keepalive_expiry=60.0),
                )
    return _rerank_client


def warmup() -> None:
    """把重排接口的 DNS/TLS 挪到启动时（实测冷调 ~1.0s，热连接 ~0.3s）。失败静默。"""
    from starforge.config import settings
    try:
        _client().post(
            RERANK_URL,
            headers={"Authorization": f"Bearer {settings.embedding_api_key}"},
            json={"model": RERANK_MODEL,
                  "input": {"query": "预热", "documents": ["预热"]},
                  "parameters": {"return_documents": False}},
        )
    except Exception:
        logger.warning("[retrieval] 重排预热失败（不影响请求）")
# 重排阈值：低于它的候选直接丢掉（一条都不达标时保底留最相关那条）。
RERANK_MIN = 0.7
# 重排载荷上限：记忆条目短，20 条足够；再多是白花调用费。
RERANK_CANDIDATES = 20


def rerank(query: str, rows: list[dict], *,
           threshold: float | None = None) -> list[dict]:
    """按重排模型重新打分并切掉噪音；不可用时原样返回（顺序不动）。

    有重排时 `rerank_score` 是**唯一的排序依据**；返回的行额外带这个字段，
    便于调用方判断"这条到底是重排保下来的，还是没重排过"。
    """
    if not rows:
        return rows

    from starforge.config import settings

    docs = [r.get("text") or "" for r in rows[:RERANK_CANDIDATES]]
    try:
        resp = _client().post(
            RERANK_URL,
            headers={"Authorization": f"Bearer {settings.embedding_api_key}"},
            json={"model": RERANK_MODEL,
                  "input": {"query": query, "documents": docs},
                  "parameters": {"return_documents": False}},
            timeout=12,
        )
        if resp.status_code != 200:
            logger.warning("[retrieval] 重排返回 %s，沿用 RRF 顺序", resp.status_code)
            return rows
        results = (resp.json().get("output") or {}).get("results") or []
    except Exception:
        logger.warning("[retrieval] 重排失败，沿用 RRF 顺序", exc_info=True)
        return rows

    scored: list[tuple[dict, float]] = []
    for item in results:
        idx = item.get("index")
        score = item.get("relevance_score")
        if isinstance(idx, int) and 0 <= idx < len(docs) and isinstance(score, (int, float)):
            scored.append((rows[idx], float(score)))
    if not scored:
        return rows

    scored.sort(key=lambda pair: pair[1], reverse=True)
    cut = RERANK_MIN if threshold is None else threshold
    kept = [{**row, "rerank_score": score} for row, score in scored if score >= cut]
    if not kept:                      # 一条都不达标时至少留最相关那条
        row, score = scored[0]
        kept = [{**row, "rerank_score": score}]
    # 重排只覆盖前 RERANK_CANDIDATES 条，其余原样跟在后面（不排序、不丢弃）
    tail = rows[RERANK_CANDIDATES:]
    return kept + tail


