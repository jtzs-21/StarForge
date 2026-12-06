"""来源累积、检索回填、知识版本与删除防回写（离线，假 mem0 / 临时 SQLite）。"""

import pytest

import starforge.sources.memory as M


class _Client:
    def has_collection(self, _name):
        return True


class _FakeMem:
    """假 mem0：add 记进 sink，search 返回预置结果。"""

    def __init__(self, sink, results=None):
        self.sink = sink
        self._results = results or []

    def add(self, text, user_id=None, metadata=None, infer=True, prompt=None):
        self.sink.append({"text": text, "metadata": dict(metadata or {})})
        return {"results": [{"id": f"id{len(self.sink)}", "memory": text, "event": "ADD"}]}

    def search(self, query, **kw):
        return {"results": self._results}


def _recall(monkeypatch, hits):
    """把混合召回换成预置结果（把旧 hit 形状换算成候选形状）。"""
    rows = [{"id": h["id"], "text": h["memory"],
             "topic": h["metadata"].get("topic", ""),
             "created_at": h["metadata"].get("created_at", ""),
             "metadata": h["metadata"], "cosine": h["score"],
             "sparse_rank": None, "rank_score": 0.03} for h in hits]
    monkeypatch.setattr(M, "hybrid_recall", lambda q, **kw: [dict(r) for r in rows])


@pytest.fixture
def env(monkeypatch, tmp_path):
    """把 mem0 / Milvus / Redis 全换成假的，DB 指到临时文件。"""
    fake = _FakeMem([])
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "mem.db")
    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    monkeypatch.setattr(M.store, "delete_by_expr", lambda *a, **k: 1)
    monkeypatch.setattr(M, "_get_memory", lambda: fake)
    monkeypatch.setattr(M, "invalidate_qa_for_topic", lambda _t: None)
    monkeypatch.setattr(M, "cache_get", lambda _k: None)
    monkeypatch.setattr(M, "cache_set", lambda *a, **k: None)
    return fake


def _hit(topic="木星", sources=None, score=0.95):
    return {"id": "a", "memory": "大红斑是反气旋风暴", "score": score,
            "metadata": {"topic": topic, "sources": sources or []},
            "score_details": {"semantic_score": score}}


# ── ① 来源累积 ────────────────────────────────────────────────────────────

def test_sources_accumulate_across_rounds(env):
    """同一主题第二轮只列了新 URL 时，第一轮的不能被覆盖掉。"""
    M.save_research("木星", ["事实一"], sources=["https://a/1", "https://a/2"])
    M.save_research("木星", ["事实二"], sources=["https://a/2", "https://b/3"])

    srcs, _ = M.load_topic_sources("木星")
    assert srcs == ["https://a/1", "https://a/2", "https://b/3"], srcs


def test_accumulate_keeps_order_and_dedupes(env):
    M.save_topic_sources("木星", ["https://a/1"])
    M.save_topic_sources("木星", ["https://a/1", "https://a/2"])
    M.save_topic_sources("木星", ["https://a/1"])
    assert M.load_topic_sources("木星")[0] == ["https://a/1", "https://a/2"]


def test_sources_of_other_topics_are_not_merged(env):
    M.save_topic_sources("木星", ["https://a/1"])
    M.save_topic_sources("火星", ["https://b/1"])
    assert M.load_topic_sources("木星")[0] == ["https://a/1"]
    assert M.load_topic_sources("火星")[0] == ["https://b/1"]


# ── ② 检索回填 ────────────────────────────────────────────────────────────

def test_search_backfills_topic_level_sources(env, monkeypatch):
    """新记忆 metadata 里没有 sources —— 检索时必须按主题补一份。"""
    _recall(monkeypatch, [_hit()])
    M.save_topic_sources("木星", ["https://a/1", "https://a/2"])

    hits = M.search_research("大红斑", user_id="u1")
    assert hits[0]["entity"]["sources"] == ["https://a/1", "https://a/2"], hits


def test_search_does_not_clobber_legacy_row_sources(env, monkeypatch):
    """老数据每条自带 sources，保留它，不要被主题表（可能是空的）覆盖。"""
    _recall(monkeypatch, [_hit(topic="旧主题", sources=["https://old/1"])])

    hits = M.search_research("旧事实", user_id="u1")
    assert hits[0]["entity"]["sources"] == ["https://old/1"], hits


def test_search_without_topic_sources_stays_empty(env, monkeypatch):
    _recall(monkeypatch, [_hit(topic="没有来源的主题")])
    hits = M.search_research("x", user_id="u1")
    assert hits[0]["entity"]["sources"] == []


# ── ③ 版本：删除后旧任务不许写回 ──────────────────────────────────────────

def test_stale_write_is_rejected_after_delete(env):
    assert M.save_research("木星", ["事实"], expected_generation=0) == 1
    assert len(env.sink) == 1

    M.delete_research("木星")           # 删除版本 0 → 1
    assert M.memory_generation() == 1

    assert M.save_research("木星", ["旧任务的内容"], expected_generation=0) == 0
    assert len(env.sink) == 1, "删除后的旧任务把记忆写回来了"

    # 新一轮（拿到新版本）照常能写
    assert M.save_research("木星", ["新一轮的内容"], expected_generation=1) == 1
    assert len(env.sink) == 2


def test_write_guard_blocks_stale_background_write(env):
    """write_guard 是记忆 agent + memory_save 工具那条路的版本通道。"""
    with M.write_guard(0):
        M.delete_research("木星")
        assert M.save_research("木星", ["事实"]) == 0
        assert env.sink == [], "guard 内的旧版本写入漏过了校验"
        M.save_topic_sources("木星", ["https://a/1"])
        assert M.load_topic_sources("木星")[0] == [], "来源也被旧任务写回来了"


def test_memory_save_tool_respects_guard(env):
    """记忆 agent 走的就是这个工具 —— 版本必须能穿过工具层生效。"""
    import starforge.tools.memory_tools as T

    with M.write_guard(0):
        M.delete_research("木星")                    # 删除版本 0 → 1
        T.memory_save.invoke({"content": "木星有 79 颗卫星。", "topic": "木星"})

    assert env.sink == [], "memory_save 工具绕过了版本校验，把删除的内容写回来了"


def test_write_guard_none_means_no_check(env):
    """评测 / 脚本直写不携带版本，照常写入。"""
    with M.write_guard(None):
        assert M.save_research("木星", ["事实"]) == 1


def test_write_advances_cache_generation_only(env):
    M.save_research("木星", ["事实"])
    assert M.memory_generation() == 0, "写入不该推进删除版本"
    assert M.memory_cache_generation() == 1


def test_search_cache_key_carries_generations(env, monkeypatch):
    keys = []
    monkeypatch.setattr(M, "cache_get", lambda k: keys.append(k) or None)
    M.search_research("同一句话", user_id="u1")
    M._advance_generation()             # 删除版本变化 → 键必须变
    M.search_research("同一句话", user_id="u1")
    assert len(set(keys)) == 2, f"删除后检索缓存键没变: {keys}"


# ── ④ 删除顺序与写入锁 ────────────────────────────────────────────────────

def test_delete_publishes_sources_and_revision_before_cache_invalidation(env, monkeypatch):
    order = []
    M.save_topic_sources("木星", ["https://a/1"])

    def delete_memory(*a, **k):
        order.append("memory")
        assert M.load_topic_sources("木星")[0] == ["https://a/1"]
        assert M.memory_generation() == 0
        return 2

    def invalidate(topic):
        order.append("cache")
        assert M.load_topic_sources(topic)[0] == []
        assert M.memory_generation() == 1

    monkeypatch.setattr(M.store, "delete_by_expr", delete_memory)
    monkeypatch.setattr(M, "invalidate_qa_for_topic", invalidate)

    assert M.delete_research("木星") == 2
    assert order == ["memory", "cache"], order
    assert M.memory_generation() == 1


def test_failed_milvus_delete_keeps_sources(env, monkeypatch):
    """Milvus 删除失败时不能先删来源 —— 否则留下"有记忆、无来源"。"""
    M.save_topic_sources("木星", ["https://a/1"])

    def boom(*a, **k):
        raise RuntimeError("Milvus 挂了")

    monkeypatch.setattr(M.store, "delete_by_expr", boom)
    with pytest.raises(RuntimeError):
        M.delete_research("木星")
    assert M.load_topic_sources("木星")[0] == ["https://a/1"]


def test_write_and_delete_share_one_lock(env, monkeypatch):
    """写入与删除必须走同一把锁，否则并发时会出现"删到一半又写回来"。"""
    entered = []
    real = M.threading.RLock()

    class _Spy:
        def __enter__(self):
            entered.append("enter")
            return real.__enter__()

        def __exit__(self, *args):
            return real.__exit__(*args)

    monkeypatch.setattr(M, "_mutation_lock", _Spy())
    M.save_research("木星", ["事实"])
    M.delete_research("木星")
    assert len(entered) == 2, f"两条路径没有都进锁: {entered}"


# ── 编排层：版本从 begin_turn 一路带到后台线程 ────────────────────────────

def test_begin_turn_captures_generation(monkeypatch):
    import starforge.orchestration.multiagent as ma
    monkeypatch.setattr(ma, "memory_generation", lambda: 7)
    assert ma.begin_turn_node(ma.AgentState())["memory_revision"] == 7


class _Agent:
    def __init__(self):
        self.calls = 0

    def invoke(self, payload):
        self.calls += 1
        return {}


def test_creator_worker_skips_when_topic_deleted(monkeypatch):
    """用户删了主题之后，这一轮的后台 agent 连起都不该起。"""
    import starforge.orchestration.multiagent as ma
    agent = _Agent()
    monkeypatch.setattr(ma, "memory_creator_agent", agent)
    monkeypatch.setattr(ma, "memory_generation", lambda: 1)

    ma._memory_creator_worker({"answer": "木星有 79 颗卫星。", "topic": "木星",
                               "memory_revision": 0})
    assert agent.calls == 0, "删除后的旧任务仍然起了记忆 agent"


def test_creator_worker_runs_when_generation_matches(monkeypatch):
    import starforge.orchestration.multiagent as ma
    agent = _Agent()
    monkeypatch.setattr(ma, "memory_creator_agent", agent)
    monkeypatch.setattr(ma, "memory_generation", lambda: 0)
    monkeypatch.setattr(ma, "harvest_sources", lambda _a: [])

    ma._memory_creator_worker({"answer": "木星有 79 颗卫星。", "topic": "木星",
                               "memory_revision": 0})
    assert agent.calls == 1


def test_creator_worker_without_revision_still_runs(monkeypatch):
    """直接调用（没有 begin_turn）时不该被版本机制误伤。"""
    import starforge.orchestration.multiagent as ma
    agent = _Agent()
    monkeypatch.setattr(ma, "memory_creator_agent", agent)
    monkeypatch.setattr(ma, "harvest_sources", lambda _a: [])

    ma._memory_creator_worker({"answer": "火星有水冰。", "topic": "火星"})
    assert agent.calls == 1
