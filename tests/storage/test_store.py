"""Milvus 直连存储层（starforge.core.store）—— 集合 schema 与管理查询。"""
import uuid

import pytest

from starforge.core import store as S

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
    """直接插行做夹具（不走被测模块的写函数，防测试一坏全红）。"""
    c.insert(collection_name=name, data=rows if rows is not None else _rows())

# ── 一、把集合建对（本文件的重心） ─────────────────────────────────────────

def test_collection_created_with_chinese_analyzer(col):
    """建表必须带中文 analyzer —— 这是 BM25 对中文有效的前提：不带 `analyzer_params`"""
    c, name = col
    S.create_collection(c, name)
    toks = S.verify_analyzer(c, name)
    assert len(toks) > 3, f"中文没被切词，退回整句了: {toks}"
    assert any("木星" in t for t in toks), f"分词结果不含'木星': {toks}"

def test_bm25_actually_scores_on_chinese(col):
    """切了词还不够，BM25 得真打出分来。"""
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
    """写入后**立即可读** + metadata 原样取回。"""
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
    """过滤表达式必须真的生效。"""
    c, name = col
    S.create_collection(c, name)
    _seed(c, name)
    assert S.query_rows(c, name, expr='metadata["topic"] == "不存在的主题"') == []
    assert S.query_rows(c, name, expr='metadata["user_id"] == "u2"')[0]["id"] == "c"

def test_count_missing_collection_is_zero():
    c = _client_or_skip()
    assert S.count(c, "__definitely_not_a_collection__") == 0

def test_delete_by_expr(col):
    c, name = col
    S.create_collection(c, name)
    _seed(c, name)
    assert S.delete_by_expr(c, name, 'metadata["topic"] == "木星"') == 1
    assert S.count(c, name) == 2
