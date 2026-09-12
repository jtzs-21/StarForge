"""Milvus 直连存储层 —— 集合 schema 的定义者，管理查询的底座。

**它现在的角色**（2026-09-12 起）：mem0 负责记忆的**写入与检索**
（`starforge.memory._get_memory()`），本模块负责
**定义集合 schema**（中文 analyzer + BM25 + 稠密向量）与**管理类查询**
（列表 / 主题 / 计数 / 按主题或 id 删除）。两者读写的是**同一个集合**。

当年（2026-09-11）这个模块是"取代 mem0"而生的。2026-09-12 用户要求换回 mem0，
之所以能换回来而不再翻车，靠的是三件事 —— **每一条都对应一个曾经踩过的坑**，
而且它们至今仍然活着，只是被按住了：

1. **提取提示词硬编码**：`_add_to_vector_store` 里的 `ADDITIVE_EXTRACTION_PROMPT`
   写死"Every piece of memorable information must be captured…"（穷举偏向），
   当年把一条观星回答抽成 14 条、混进"月照97%"。
   *现状*：靠 `add(prompt=...)` 传 `starforge.memory._EXTRACT_INSTRUCTIONS`
   （中文/时效/不泛化）。它进的是 `## Custom Instructions` 段，mem0 自称
   "highest priority"，但**压不过 system prompt 里的穷举倾向**，只是缓解。
   最大的不确定项 —— 实测过偶发全英文输出。
2. **`lemmatize_for_bm25` 破坏中文**：它把中文丢给**英文** spaCy 模型，
   结果写进 `text_lemmatized`，而写入时用 `text_lemmatized or data` 填 `text`
   —— 非空残片会覆盖正确正文。实测：
     '观测木星前需让眼睛适应黑暗约 20 分钟，要用也请用红光手电'
       → '观测木星前需让眼睛适应黑暗约 20'      （后半句没了）
   **注意它看起来像"偶发"**：纯中文句子会返回空串、被 `or` 兜回原文（安全），
   **只有含数字或英文的才被截断** —— 抽查时只抽纯中文就会得出"没问题"的错结论
   （2026-09-12 就犯过这个错）。
   *现状*：`starforge.memory` 在 import 时把 `mem0.memory.main.lemmatize_for_bm25`
   换成恒等函数，由 `tests/test_mem0_compat.py` 守着。
3. **`Memory.search()` 的条数参数是 `top_k`**，传 `limit=` 会被 `**kwargs`
   **静默吞掉**（不报错、不生效）。当年"超量召回"那行代码从未执行过。
   *现状*：用 `top_k=`，同样由 `tests/test_mem0_compat.py` 守着。

直连 pymilvus 的这部分仍然有价值，别删：
- 中文分词交给 **Milvus 服务端 analyzer**（`{"type": "chinese"}`），不需要 Python
  jieba。**mem0 自建集合时反而不带 analyzer_params** —— 复用我们这个集合，
  BM25 的分词质量比它自己建的更好；
- 混合检索用 Milvus **原生 `hybrid_search` + 内置 `RRFRanker(60)`**，不必手写融合。

以下调用细节全部在本机 Milvus **2.6.21 服务端 / pymilvus 2.5.18 客户端上实测过**，
不是照抄文档（文档在这几处是错的，见各函数内注释）。
"""
import logging
import threading
import uuid

from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    RRFRanker,
)

from starforge.config import settings

logger = logging.getLogger("starforge")

COLLECTION_DEFAULT = "starforge_memory"
DIM = 1024
# 建索引时的 BM25 参数。k1 控制词频饱和、b 控制长度归一，用 Milvus 默认值即可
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

    必须一次建对：实测 `analyzer_params` **建完之后无法修改**
    （`alter_collection_field` 报 `analyzer_params does not allow update`），
    想换分词器只能重建集合、重灌数据。

    几个实测校正（文档里是错的或没写）：
    - analyzer 类型是 `{"type": "chinese"}`；写成 `{"type": "jieba"}` 会报
      `unknown build-in analyzer type: jieba`（jieba 是 tokenizer 名，不是 analyzer 名）
    - 稀疏索引的 `metric_type` 必须是 `"BM25"`（用 `"IP"` 只在手工喂稀疏向量时才对）
    - `MilvusClient.create_collection` **没有** `functions=` 参数，BM25 Function
      只能通过 schema 的 `add_function` 挂上去
    - `sparse` 字段由 BM25 函数自动填充，**不要**手动插入
    """
    if client.has_collection(name):
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=512)
    schema.add_field("vectors", DataType.FLOAT_VECTOR, dim=DIM)
    # 全文检索字段：enable_analyzer 与 analyzer_params 缺一不可。
    # 少了 analyzer_params 会退化成 standard analyzer —— 中文几乎不切词
    # （"木星大红斑是木星上最大的反气旋风暴" 会变成一整个 token），BM25 恒为 0。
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


def embed(text: str) -> list[float]:
    """取文本向量（与记忆系统其余部分共用一个 DashScope 客户端）。"""
    from starforge.cache import _embed
    return _embed(text)


def new_id() -> str:
    return uuid.uuid4().hex


def insert_rows(client: MilvusClient, name: str, rows: list[dict]) -> int:
    """插入记忆行。rows 每项：{"id", "text", "vectors", "metadata"}。

    不要往 dict 里放 `sparse`：它是 BM25 函数的输出字段，手动提供会报
    `DataNotMatchException: Attempt to insert an unexpected function output field`。
    """
    if not rows:
        return 0
    res = client.insert(collection_name=name, data=rows)
    return int(res.get("insert_count", 0))


def hybrid_search(client: MilvusClient, name: str, query: str, vector: list[float],
                  limit: int, expr: str | None = None) -> list[dict]:
    """语义 + BM25 双路召回，用 Milvus 内置 RRFRanker(60) 按**排名**融合。

    为什么用 RRF 而不是分数加权：两路分数量纲完全不同（余弦 0~1 vs BM25
    可以到 3+），加权需要归一化，而中文 BM25 的分数分布极不稳定——
    我们此前放弃混合检索正是因为"分数融合"在中文上失效。RRF 只看排名，绕开这个问题。

    实测的两个坑：
    - `AnnSearchRequest` 的 `param` 在 pymilvus 2.5.18 是**必填位置参数**
      （文档示例省略了它，照抄会 TypeError）；传 `{}` 或 `{"metric_type": "BM25"}` 都行
    - `hybrid_search(filter=...)` 这个 kwarg 会被**静默忽略**（不报错、返回全量）。
      过滤表达式必须写在**每一个** AnnSearchRequest 的 `expr` 上

    另：`output_fields` 不能包含 `sparse`（BM25 生成的稀疏向量不可输出）。
    """
    wide = max(limit * 4, 20)
    # expr 必须在构造时传（实测 `AnnSearchRequest.expr` 是只读属性，赋值报
    # "property 'expr' has no setter"）。两路都要带：只写一路会让另一路逃过过滤，
    # RRF 融合后仍然把全量结果带回来。
    kw = {"expr": expr} if expr else {}
    dense = AnnSearchRequest(data=[vector], anns_field="vectors",
                             param={"metric_type": "COSINE"}, limit=wide, **kw)
    sparse = AnnSearchRequest(data=[query], anns_field="sparse", param={}, limit=wide, **kw)
    res = client.hybrid_search(
        collection_name=name, reqs=[dense, sparse], ranker=RRFRanker(60),
        limit=limit, output_fields=["text", "metadata"],
        # 写入后立刻检索需要显式一致性：默认 Bounded staleness 有可见性延迟，
        # 实测刚插入就查会返回空数组
        consistency_level="Strong",
    )
    return list(res[0]) if res else []


def search_dense(client: MilvusClient, name: str, vector: list[float],
                 limit: int, expr: str | None = None) -> list[dict]:
    """语义检索，返回原始**余弦相似度**在 `distance` 上。

    注意用 `search_params=` 而不是 `param=`（传 `param=` 会报
    "got multiple values for argument 'param'"）。
    """
    kw = {"filter": expr} if expr else {}
    res = client.search(
        collection_name=name, data=[vector], anns_field="vectors",
        search_params={"metric_type": "COSINE"}, limit=limit,
        output_fields=["text", "metadata"], consistency_level="Strong", **kw,
    )
    return list(res[0]) if res else []


def search_sparse(client: MilvusClient, name: str, query: str,
                  limit: int, expr: str | None = None) -> list[dict]:
    """BM25 全文检索，返回 BM25 得分在 `distance` 上（量级常在 3~12，不是 0~1）。

    `data` 传**原始文本**而不是向量——BM25 分支由 Milvus 服务端用该文本查询稀疏索引。
    """
    kw = {"filter": expr} if expr else {}
    res = client.search(
        collection_name=name, data=[query], anns_field="sparse",
        search_params={}, limit=limit,
        output_fields=["text", "metadata"], consistency_level="Strong", **kw,
    )
    return list(res[0]) if res else []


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


def delete_by_ids(client: MilvusClient, name: str, ids: list[str]) -> int:
    """按主键删除。比起拼 filter 表达式，这是**结构上免疫注入**的删法。"""
    if not ids:
        return 0
    res = client.delete(collection_name=name, ids=ids)
    return int(res.get("delete_count", 0))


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
