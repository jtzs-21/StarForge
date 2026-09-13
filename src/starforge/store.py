"""Milvus 直连存储层 —— 定义集合 schema（中文 analyzer + BM25 + 稠密向量），
并提供管理类查询（列表 / 主题 / 计数 / 删除）。

记忆的写入与检索由 mem0 负责（见 `memory.py`），两者读写同一个集合。

以下调用细节在 Milvus 2.6.21 / pymilvus 2.5.18 上实测过，与文档不符之处见各函数注释。
"""
import logging
import threading

from pymilvus import (
    DataType,
    Function,
    FunctionType,
    MilvusClient,
)

from starforge.config import settings

logger = logging.getLogger("starforge")

COLLECTION_DEFAULT = "starforge_memory"
DIM = 1024
# 稀疏索引算法。k1/b 这两个 BM25 参数用 Milvus 默认值，此处不指定。
_BM25_PARAMS = {"inverted_index_algo": "DAAT_MAXSCORE"}

_client = None
# 懒加载需加锁：LangGraph 同步节点跑在工作线程，后台记忆线程又是另一个线程
_client_lock = threading.Lock()


def get_client() -> MilvusClient:
    """进程级 MilvusClient 单例（线程安全，双检锁）。"""
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            _client = MilvusClient(uri=settings.milvus_uri, token="")
    return _client


def create_collection(client: MilvusClient, name: str = COLLECTION_DEFAULT) -> None:
    """按「中文 BM25 + 稠密向量」建集合；已存在则不动。

    **必须一次建对**：`analyzer_params` 建完之后**无法修改**，想换分词器只能重建
    集合、重灌数据。几个实测校正（文档里是错的或没写）：
    - analyzer 类型是 `{"type": "chinese"}`；写 `jieba` 会报 unknown analyzer type
      （jieba 是 tokenizer 名，不是 analyzer 名）
    - 稀疏索引的 `metric_type` 必须是 `"BM25"`（`"IP"` 只在手工喂稀疏向量时才对）
    - `MilvusClient.create_collection` **没有** `functions=`，BM25 Function 只能经
      schema 的 `add_function` 挂上去
    - `sparse` 由 BM25 函数自动填充，**不要**手动插
    """
    if client.has_collection(name):
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=512)
    schema.add_field("vectors", DataType.FLOAT_VECTOR, dim=DIM)
    # 全文检索字段：enable_analyzer 与 analyzer_params 缺一不可 —— 少了后者会退化成
    # standard analyzer，中文几乎不切词（整句变成一个 token），BM25 恒为 0。
    schema.add_field(
        "text", DataType.VARCHAR, max_length=65535,
        enable_analyzer=True, analyzer_params={"type": "chinese"},
    )
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("metadata", DataType.JSON)
    schema.add_function(Function(
        name="bm25", function_type=FunctionType.BM25,
        input_field_names=["text"], output_field_names=["sparse"],
    ))

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vectors", index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(
        field_name="sparse", index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25", params=_BM25_PARAMS,
    )
    client.create_collection(collection_name=name, schema=schema, index_params=index_params)
    logger.info("[store] 已建集合 %s（中文 analyzer + BM25 + 稠密向量）", name)


def verify_analyzer(client: MilvusClient, name: str = COLLECTION_DEFAULT,
                    sample: str = "木星大红斑是木星上最大的反气旋风暴") -> list[str]:
    """返回集合 text 字段的实际分词结果，用于建表/迁移后确认中文分词真的生效。

    这是迁移的**前置闸**：分词结果是一整句（而非"木星/大/红斑/…"）说明
    analyzer 没配上，此时应当中止而不是继续灌数据。

    注意 `run_analyzer` 返回的是 `AnalyzeResult` 对象（不是 list，也不能直接迭代），
    真正的 token 列表在 `.tokens` 上。
    """
    return list(client.run_analyzer(sample, collection_name=name, field_name="text").tokens)


# 注：这里曾有一批自建检索/写入函数（`embed` / `insert_rows` / `hybrid_search` / …），
# **2026-09-12 已删除**（mem0 换回来后它们零调用）。那些 docstring 记着几条 Milvus
# 实测校正（如 `hybrid_search(filter=...)` 被静默忽略、`search_params=` 不能写成
# `param=`），需要时从 git 历史取回。


def query_rows(client: MilvusClient, name: str, expr: str = "",
               limit: int = 100, offset: int = 0) -> list[dict]:
    """按表达式查询（不过滤时 expr 传空串）。返回 [{"id","text","metadata"}]。"""
    if not client.has_collection(name):
        return []
    return client.query(
        collection_name=name, filter=expr or "",
        output_fields=["id", "text", "metadata"],
        limit=limit, offset=offset, consistency_level="Strong",
    )


def delete_by_expr(client: MilvusClient, name: str, expr: str) -> int:
    if not expr:
        return 0
    res = client.delete(collection_name=name, filter=expr)
    return int(res.get("delete_count", 0))


def count(client: MilvusClient, name: str = COLLECTION_DEFAULT) -> int:
    """集合内可见条数。用 query 计数而非 row_count：后者含逻辑删除残留。"""
    if not client.has_collection(name):
        return 0
    rows = client.query(collection_name=name, filter="", output_fields=["id"],
                        limit=16384, consistency_level="Strong")
    return len(rows)
