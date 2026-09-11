"""Milvus 直连存储层（starforge.store）。

**需要真实 Milvus**：连不上就整体跳过，不让离线测试套件因此变红。
跑在临时集合上，用完即删。

这里不调 embedding API——稠密分支喂一个固定假向量即可。测试要验的是
"建表 / 中文分词 / 写入 / 混合检索 / 过滤 / 删除"这条链路通不通，
不是向量质量（那是度量工具的事）。
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402

from starforge import store as S  # noqa: E402

# 1024 维假向量：稠密分支能跑通即可，语义质量不在这层验证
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


# ── 建表与中文分词 ─────────────────────────────────────────────────────────

def test_chinese_analyzer_is_active(col):
    """建表时必须带上中文 analyzer。

    不带 analyzer_params 会退化成 standard analyzer —— 中文几乎不切词
    （"木星大红斑是…" 会变成一整个 token），BM25 恒为 0。这是这次改造的病根，
    也是这条测试存在的理由。
    """
    c, name = col
    S.create_collection(c, name)
    toks = S.verify_analyzer(c, name)
    assert len(toks) > 3, f"中文没被切词，退回整句了: {toks}"
    assert any("木星" in t for t in toks), f"分词结果不含'木星': {toks}"


def test_create_collection_is_idempotent(col):
    """重复调用不该报错，也不该丢数据。"""
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    S.create_collection(c, name)          # 再来一次
    assert S.count(c, name) == 3


# ── 写入与读取 ─────────────────────────────────────────────────────────────

def test_insert_and_query_roundtrip(col):
    c, name = col
    S.create_collection(c, name)
    assert S.insert_rows(c, name, _rows()) == 3
    rows = S.query_rows(c, name, limit=10)
    assert len(rows) == 3
    texts = {r["text"] for r in rows}
    assert any("木星大红斑" in t for t in texts)
    # metadata 要能原样取回——topic/sources 都靠它
    assert {r["metadata"]["topic"] for r in rows} == {"木星", "土星", "黑洞"}


def test_insert_empty_is_noop(col):
    c, name = col
    S.create_collection(c, name)
    assert S.insert_rows(c, name, []) == 0


def test_count_missing_collection_is_zero():
    c = _client_or_skip()
    assert S.count(c, "__definitely_not_a_collection__") == 0


# ── 混合检索 ───────────────────────────────────────────────────────────────

def test_keyword_branch_finds_exact_term(col):
    """BM25 分支必须能命中——这正是改造前恒为 0 的那条路径。"""
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    hits = S.search_sparse(c, name, "木星大红斑", limit=3)
    assert hits, "BM25 一条都没命中 —— 中文检索又坏回去了"
    assert hits[0]["id"] == "a"
    assert float(hits[0]["distance"]) > 0, f"BM25 得分为 0: {hits[0]}"


def test_hybrid_search_fuses_two_paths(col):
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    hits = S.hybrid_search(c, name, "木星大红斑", FAKE_VEC, limit=3)
    assert hits, "混合检索无结果"
    # RRF 融合后的分数是 1/(k+rank) 量级，不是余弦
    assert 0 < float(hits[0]["distance"]) < 1


def test_expr_filter_is_actually_applied(col):
    """过滤必须真的生效。

    实测坑：`hybrid_search(filter=...)` 这个 kwarg 会被**静默忽略**（不报错、
    返回全量）。过滤只能写在每个 AnnSearchRequest 的 `expr` 上。
    这条测试用一个必然无匹配的条件验证——若过滤被忽略，会返回全部条目。
    """
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    hits = S.hybrid_search(c, name, "木星大红斑", FAKE_VEC, limit=5,
                           expr='metadata["topic"] == "不存在的主题"')
    assert hits == [], f"过滤被忽略了，返回了 {len(hits)} 条"


def test_user_filter_isolates(col):
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    hits = S.hybrid_search(c, name, "木星大红斑", FAKE_VEC, limit=5,
                           expr='metadata["user_id"] == "u2"')
    assert {h["id"] for h in hits} == {"c"}, "user_id 过滤没起作用"


def test_consistency_read_after_write(col):
    """写入后必须立即可读。

    默认 Bounded staleness 有可见性延迟，实测刚插入就查会返回空数组；
    每个检索/查询都显式带了 consistency_level="Strong" 就是为了这个。
    """
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows()[:1])
    assert S.search_sparse(c, name, "木星大红斑", limit=1), "写入后立刻检索读不到"


# ── 删除 ───────────────────────────────────────────────────────────────────

def test_delete_by_ids(col):
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    assert S.delete_by_ids(c, name, ["a", "b"]) == 2
    assert S.count(c, name) == 1


def test_delete_by_expr(col):
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    assert S.delete_by_expr(c, name, 'metadata["topic"] == "木星"') == 1
    assert S.count(c, name) == 2


def test_delete_empty_ids_is_noop(col):
    c, name = col
    S.create_collection(c, name)
    S.insert_rows(c, name, _rows())
    assert S.delete_by_ids(c, name, []) == 0
    assert S.count(c, name) == 3
