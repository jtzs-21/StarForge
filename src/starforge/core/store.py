"""Milvus 直连存储层：集合 schema（中文 analyzer + BM25 + 稠密向量）+ 管理查询；写入与检索由 mem0 负责。"""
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
_BM25_PARAMS = {"inverted_index_algo": "DAAT_MAXSCORE"}

_client = None
_client_lock = threading.Lock()


def get_client() -> MilvusClient:
    """进程级 MilvusClient 单例（线程安全，双检锁）。"""
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            _client = MilvusClient(uri=settings.milvus_uri, token="", timeout=3.0)
    return _client


def create_collection(client: MilvusClient, name: str = COLLECTION_DEFAULT) -> None:
    """按「中文 BM25 + 稠密向量」建集合；已存在则不动。"""
    if client.has_collection(name):
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=512)
    schema.add_field("vectors", DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field(
        "text", DataType.VARCHAR, max_length=65535,
        enable_analyzer=True, analyzer_params={"type": "chinese"},
    )
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("metadata", DataType.JSON)
    # 配置BM25内置函数，存入的text会被milvus底层自动分词，然后经过BM25计算每个词的权重然后存入sparse
    # 用字典存储{12:0.1, 25:0.2}，上面定义了中文分词，milvus底层会调用类似“jieba”这样的词表字典，会把每个词转换成对应的id，所以12表示词对应的id，0.1表示经过BM25计算的词的权重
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
    """返回集合 text 字段的实际分词结果，用于建表/迁移后确认中文分词真的生效。"""
    return list(client.run_analyzer(sample, collection_name=name, field_name="text").tokens)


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
    rows = client.query(collection_name=name, filter="", output_fields=["count(*)"],
                        consistency_level="Strong")
    return int(rows[0]["count(*)"]) if rows else 0
