"""Milvus 直连存储层（starforge.store）—— 集合 schema 与管理查询。

**需要真实 Milvus**：连不上就整体跳过，不让离线测试套件因此变红。
跑在临时集合上，用完即删。

**这份测试在 2026-09-12 缩过一次**：换回 mem0 之后，写入/检索/自实现的融合
都归 mem0 了，`store` 里那批函数（`insert_rows`/`search_dense`/`search_sparse`/
`hybrid_search`/`delete_by_ids`/`embed`/`new_id`）零调用，连同它们的测试一起删除。
留下的只测**这个模块现在真正负责的两件事**：

1. **把集合建对** —— 尤其是 `text` 字段必须带中文 analyzer。mem0 自己建表时
   `analyzer_params` 是缺的（`mem0/vector_stores/milvus.py:97`），中文不切词、
   BM25 恒为 0，而且建完之后**改不了**。这条是整份文件最重要的一条。
2. **管理查询** —— `query_rows` / `count` / `delete_by_expr`，以及它们依赖的
   过滤表达式与强一致性读。

不调 embedding API：稠密分支喂固定假向量即可（语义质量不在这层验证）。
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402

from starforge import store as S  # noqa: E402

# 1024 维假向量：稠密分支能跑通即可
FAKE_VEC = [0.01] * 1024


def _client_or_skip():
    try:
        c = S.get_client()
        c.list_collections()
        return c
    except Exception as exc:            # Milvus 没起、网络不通
        pytest.skip(f"Milvus 不可用，跳过存储层测试: {exc}")


@pytest.fixture
def col():
    """临时集合，测试后删除。"""
    c = _client_or_skip()
    name = f"__test_store_{uuid.uuid4().hex[:8]}"
    yield c, name
    try:
        c.drop_collection(name)
    except Exception:
        pass


def _rows():
    return [
        {"id": "a", "text": "木星大红斑是木星上最大的反气旋风暴，持续至少 200 年。",
         "vectors": FAKE_VEC, "metadata": {"topic": "木星", "user_id": "u1"}},
        {"id": "b", "text": "土星环由无数冰粒与岩石碎块构成。",
         "vectors": FAKE_VEC, "metadata": {"topic": "土星", "user_id": "u1"}},
        {"id": "c", "text": "黑洞的事件视界是时空边界，越过之后无法逃逸。",
         "vectors": FAKE_VEC, "metadata": {"topic": "黑洞", "user_id": "u2"}},
    ]


def _seed(c, name, rows=None):
    """直接插行做夹具。

    原先走 `S.insert_rows`，那个函数已随 mem0 接手写入而删除；直接调
    MilvusClient 等价，且让这份测试不再依赖被测模块自己的写函数
    （否则"写坏了导致读测试也红"，定位会变难）。
    """
    c.insert(collection_name=name, data=rows if rows is not None else _rows())


# ── 一、把集合建对（本文件的重心） ─────────────────────────────────────────

def test_collection_created_with_chinese_analyzer(col):
    """建表必须带中文 analyzer —— 这是 BM25 对中文有效的前提。

    不带 `analyzer_params` 会退化成 standard analyzer，中文几乎不切词
    （"木星大红斑是木星上最大的反气旋风暴" 变成一整个 token）→ BM25 恒为 0。
    **mem0 自己建表就是不带的那一种**，所以必须由我们建。
    """
    c, name = col
    S.create_collection(c, name)
    toks = S.verify_analyzer(c, name)
    assert len(toks) > 3, f"中文没被切词，退回整句了: {toks}"
    assert any("木星" in t for t in toks), f"分词结果不含'木星': {toks}"


def test_bm25_actually_scores_on_chinese(col):
    """切了词还不够，BM25 得真打出分来。

    这条是 `test_collection_created_with_chinese_analyzer` 的下游验证：
    分词对了但稀疏索引建错（比如 `metric_type` 写成 "IP" 而不是 "BM25"），
    分数照样是 0。mem0 的混合检索就靠这一路，它哑了整个融合就只剩语义。

    直接用原生 `search` 查 `sparse` 字段，不走 store 的封装（那个已删）——
    `data` 传**原始文本**，BM25 分支由服务端用它查稀疏索引。
    """
    c, name = col
    S.create_collection(c, name)
    _seed(c, name)
    res = c.search(collection_name=name, data=["木星大红斑"], anns_field="sparse",
                   search_params={}, limit=3, output_fields=["text"],
                   consistency_level="Strong")
    hits = list(res[0]) if res else []
    assert hits, "BM25 一条都没命中 —— 中文检索又坏回去了"
    assert hits[0]["id"] == "a", f"命中的不是最相关那条: {hits}"
    assert float(hits[0]["distance"]) > 0, f"BM25 得分为 0: {hits[0]}"


def test_create_collection_is_idempotent(col):
    """重复调用不该报错，也不该丢数据。"""
    c, name = col
    S.create_collection(c, name)
    _seed(c, name)
    S.create_collection(c, name)          # 再来一次
    assert S.count(c, name) == 3


# ── 二、管理查询 ───────────────────────────────────────────────────────────

def test_query_rows_roundtrip(col):
    c, name = col
    S.create_collection(c, name)
    _seed(c, name)
    rows = S.query_rows(c, name, limit=10)
    assert len(rows) == 3
    texts = {r["text"] for r in rows}
    assert any("木星大红斑" in t for t in texts)
    # metadata 要能原样取回 —— topic / created_at 都靠它，主题详情页直接读
    assert {r["metadata"]["topic"] for r in rows} == {"木星", "土星", "黑洞"}


def test_query_rows_applies_expr_filter(col):
    """过滤表达式必须真的生效。

    实测坑：`hybrid_search(filter=...)` 那个 kwarg 会被**静默忽略**
    （不报错、返回全量）。现在虽然不走 hybrid_search 了，但 `query_rows` /
    `delete_by_expr` 的 `expr` 同样不能写错位置 —— 这条用一个必然无匹配的
    条件验证：若过滤被忽略，会返回全部条目。
    """
    c, name = col
    S.create_collection(c, name)
    _seed(c, name)
    assert S.query_rows(c, name, expr='metadata["topic"] == "不存在的主题"') == []
    assert S.query_rows(c, name, expr='metadata["user_id"] == "u2"')[0]["id"] == "c"


def test_query_rows_read_after_write(col):
    """写入后必须立即可读。

    默认 Bounded staleness 有可见性延迟，实测刚插入就查会返回空数组；
    `query_rows` / `count` 都显式带 `consistency_level="Strong"` 就是为了这个。
    """
    c, name = col
    S.create_collection(c, name)
    _seed(c, name, _rows()[:1])
    assert S.query_rows(c, name, limit=5), "写入后立刻查询读不到"


def test_count_missing_collection_is_zero():
    c = _client_or_skip()
    assert S.count(c, "__definitely_not_a_collection__") == 0


def test_delete_by_expr(col):
    c, name = col
    S.create_collection(c, name)
    _seed(c, name)
    assert S.delete_by_expr(c, name, 'metadata["topic"] == "木星"') == 1
    assert S.count(c, name) == 2
