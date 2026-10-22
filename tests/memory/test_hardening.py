"""记忆与缓存一致性的隔离回归。"""

import json

import pytest

import starforge.sources.memory as M
import starforge.core.cache as C


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "memory.db")
    monkeypatch.setattr(M, "cache_get", lambda _: None)
    monkeypatch.setattr(M, "cache_set", lambda *a, **kw: None)
    monkeypatch.setattr(M, "invalidate_qa_for_topic", lambda _: None)


def test_memory_initialization_failure_is_optional(monkeypatch):
    def broken():
        raise RuntimeError("Milvus 离线")
    monkeypatch.setattr(M, "_get_memory", broken)
    assert M.search_research("木星") == []


def test_mem0_empty_results_falls_back_to_raw_insert(monkeypatch):
    """抽不到东西就 infer=False 原文入库（b301982 之前的既有做法，后被删掉）。

    现场指纹：灶神星首次提问却一条没存进去，日志只有
    `Error parsing extraction response: Expecting ',' delimiter` +
    「抽取无新增条目——判定为重复或已存在」——mem0 抽到坏 JSON 只返回空
    results，被当成「重复」静默丢弃。
    """
    calls = []

    class Memory:
        def add(self, text, **kwargs):
            calls.append(kwargs)
            if kwargs.get("infer") is not False:
                return {"results": []}
            return {"results": [{"id": "1", "memory": text, "event": "ADD"}]}

    monkeypatch.setattr(M, "_get_memory", lambda: Memory())
    assert M.save_research("灶神星", "灶神星是主小行星带中质量第二大的天体。") == 1
    assert [c["infer"] for c in calls] == [True, False], \
        f"空 results 应降级 infer=False 原文入库，实际 {[(c['infer']) for c in calls]}"


def test_extracted_result_does_not_fall_back(monkeypatch):
    """抽到东西就正常入库，不得再原文补一份（否则同一段存两遍）。"""
    calls = []

    class Memory:
        def add(self, text, **kwargs):
            calls.append(kwargs)
            if kwargs.get("infer") is False:
                raise AssertionError("已抽出条目，不应再降级原文入库")
            return {"results": [{"id": "1", "memory": "灶神星是矮行星候选体", "event": "ADD"}]}

    monkeypatch.setattr(M, "_get_memory", lambda: Memory())
    assert M.save_research("灶神星", "灶神星是主小行星带中质量第二大的天体。") == 1
    assert [c["infer"] for c in calls] == [True]



def test_memory_counts_only_add_and_update_events(monkeypatch):
    class Memory:
        def add(self, text, **kwargs):
            return {"results": [{"event": "ADD"}, {"event": "UPDATE"}, {"event": "NONE"}]}
    monkeypatch.setattr(M, "_get_memory", lambda: Memory())
    assert M.save_research("木星", "木星大红斑是一种巨型反气旋风暴。") == 2


def test_delete_invalidates_version_and_prevents_queued_resurrection(monkeypatch):
    class Client:
        def has_collection(self, _):
            return True
    monkeypatch.setattr(M.store, "get_client", lambda: Client())
    monkeypatch.setattr(M.store, "delete_by_expr", lambda *args: 3)
    revision = M.memory_generation()
    assert M.delete_research("木星") == 3
    assert M.memory_generation() == revision + 1
    monkeypatch.setattr(M, "_get_memory", lambda: pytest.fail("旧后台任务不能重新写入"))
    assert M.save_research("木星", "旧答案", expected_generation=revision) == 0


def test_cache_invalidation_clears_both_qa_and_retrieval(monkeypatch):
    class Redis:
        def __init__(self):
            self.data = {"qa:v2:u:x": json.dumps({"topics": ["木星"]}),
                         "qa:v2:u:y": json.dumps({"topics": ["土星"]}),
                         "mem:0:u:q": "[]"}
        def scan_iter(self, pattern, count=None):
            return [key for key in list(self.data) if key.startswith(pattern[:-1])]
        def get(self, key):
            return self.data.get(key)
        def delete(self, key):
            self.data.pop(key, None)
    r = Redis()
    monkeypatch.setattr(C, "_get_redis", lambda: r)
    C.invalidate_qa_for_topic("木星")
    assert set(r.data) == {"qa:v2:u:y"}


def test_count_uses_aggregate_not_truncated_rows():
    class Client:
        def has_collection(self, _):
            return True
        def query(self, **kwargs):
            assert kwargs["output_fields"] == ["count(*)"]
            assert "limit" not in kwargs
            return [{"count(*)": 20000}]
    assert M.store.count(Client()) == 20000


def test_expired_memory_is_demoted_not_dropped(monkeypatch):
    """超期记忆只降权、不丢弃。

    硬过滤（`age > 30 and not include_old: continue`）会让「黑洞怎么形成」这类
    稳定知识永久不可见 —— 实测库里 25 条黑洞记忆全部被挡在门外，问答只能联网。
    """
    from datetime import date, timedelta

    old = (date.today() - timedelta(days=90)).isoformat()

    class Memory:
        def search(self, *args, **kwargs):
            return {"results": [{
                "memory": "黑洞形成的核心是引力战胜一切支撑力的必然结局。",
                "metadata": {"topic": "黑洞的形成机制", "created_at": old},
                "score_details": {"semantic_score": 0.9},
            }]}

    monkeypatch.setattr(M, "_get_memory", lambda: Memory())
    monkeypatch.setattr(M, "cache_get", lambda _: None)
    monkeypatch.setattr(M, "cache_set", lambda *a, **kw: None)
    monkeypatch.setattr(M, "load_topic_sources", lambda _: ([], None))

    hits = M.search_research("黑洞怎么形成", min_score=0.75)
    assert len(hits) == 1, "超期记忆被直接丢弃了"
    assert 0 < hits[0]["score"] < 0.9, "超期记忆没有被降权"
