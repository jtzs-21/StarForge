"""记忆来源：**主题级**而不是每条一份（离线，用假对象替掉 Milvus / Redis）。

逐条挂 URL 会让 **81.6% 的槽位是重复的** —— `save_research` 把整段回答的 URL 列表写进
每条 `metadata`，而 mem0 的抽取输出里根本没有 sources 字段。来源是"这一轮查了什么"，
不是"这条事实出自哪一篇"。

本文件钉三件事：**写在哪**（主题级表）、**读成什么样**（顶层一份）、**历史数据的回退**。
"""

import starforge.sources.memory as M

# ── 夹具：把 Milvus / Redis 换成假的，把 DB 指到临时文件 ────────────────────

class _Client:
    def has_collection(self, _name):
        return True

class _FakeMem:
    """假 mem0 `Memory`：把每次 `add()` 记进 sink，供断言"写了什么"。

    真 mem0 会从一次 add 抽出若干条记忆，这里简化成一次 add 记一行 —— 本文件测的是
    **来源写在哪**（主题表 vs 每条 metadata），不是 mem0 抽几条（那由 `eval/memquality`
    端到端测评去测）。
    """

    def __init__(self, sink: list[dict]):
        self._sink = sink

    def add(self, text, user_id=None, metadata=None, infer=True, prompt=None):
        self._sink.append({"text": text, "metadata": dict(metadata or {}), "infer": infer})
        return {"results": [{"id": f"id{len(self._sink)}", "memory": text}]}

def _patch(monkeypatch, tmp_path, *, rows=None):
    """把 mem0 / Milvus / DB 都换掉。返回一个会收集写入的列表。

    `save_research` 已把算 embedding、生成 id、插行交给 `Memory.add()`，这里拦 `_get_memory`。
    """
    sink: list[dict] = []
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "mem.db")
    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    monkeypatch.setattr(M, "_get_memory", lambda: _FakeMem(sink))
    monkeypatch.setattr(M, "invalidate_qa_for_topic", lambda _t: None)
    monkeypatch.setattr(M.store, "query_rows",
                        lambda _c, _n, **kw: list(rows or []))
    return sink

# ── 写：进主题表，不进每条 metadata ────────────────────────────────────────

def test_save_writes_topic_level_not_per_row(monkeypatch, tmp_path):
    """来源写进 topic_sources，**不再**进每条记忆的 metadata —— 81.6% 冗余的回归闸。"""
    sink = _patch(monkeypatch, tmp_path)
    M.save_research("木星大红斑", ["大红斑是反气旋风暴", "风速约 432 km/h"],
                    sources=["https://a.example/x", "https://b.example/y"])

    assert len(sink) == 2
    for row in sink:
        assert "sources" not in row["metadata"], \
            f"来源又被写进每条记忆的 metadata 了（这正是 81.6% 冗余的成因）: {row['metadata']}"

    srcs, updated = M.load_topic_sources("木星大红斑")
    assert srcs == ["https://a.example/x", "https://b.example/y"]
    assert updated > 0

def test_empty_sources_do_not_clobber_existing(monkeypatch, tmp_path):
    """一次没列 URL 的回答，不构成"这个主题没有来源"的证据。

    清掉会丢掉上一轮攒下的出处；留着则由 `sources_stale` 标出它不覆盖后来新增的那些。
    """
    _patch(monkeypatch, tmp_path)
    M.save_research("潮汐锁定", ["潮汐锁定是自转与公转同步"], sources=["https://a.example/1"])
    M.save_research("潮汐锁定", ["又一条新事实"], sources=[])

    srcs, _ = M.load_topic_sources("潮汐锁定")
    assert srcs == ["https://a.example/1"], "空来源把已有来源清掉了"

# ── 写入前的时效闸（`save_research` 内部） ────────────────────────────────

def test_ephemeral_only_content_is_not_written(monkeypatch, tmp_path):
    """整段都是时效数据 → 一条都不写，**且不调 mem.add**。

    这是这道闸存在的理由：`今晚 22:47 木星中天` 对明天没有意义。不调 mem.add 同时
    堵住了"提炼为空 → 兜底 `infer=False` 存原文"那条降级路径。
    """
    sink = _patch(monkeypatch, tmp_path)
    n = M.save_research("木星观测",
                        "- 中天时间：2026年9月11日 22:47\n- 高度角：52°，方位角：168°")
    assert n == 0, f"纯时效内容写进去了: {sink}"
    assert sink == [], f"不该调 mem.add: {sink}"

def test_short_but_durable_remnant_is_still_written(monkeypatch, tmp_path):
    """**回归闸**：删掉时效句后剩下的短正文必须照写。

    阈值只挡"过滤完几乎为空"，**不挡"短"**。曾取 80 字（约两三句完整话），实测把
    `木星是太阳系最大行星。` 这种真知识一起丢掉了 —— 违反"错误代价不对称"：
    漏一句时效可逆，误杀一段真知识不可逆。现在的值是照 mem0 官方 `is_meaningful()`
    的 `< 5` 取的。
    """
    sink = _patch(monkeypatch, tmp_path)
    n = M.save_research("木星", "木星是太阳系最大行星。今晚 04:51 木星中天，高度角 21°。")
    assert n == 1, f"短但真实的耐久内容被丢弃了: {sink}"
    assert "木星是太阳系最大行星" in sink[0]["text"], sink
    assert "04:51" not in sink[0]["text"], "时效句没被过滤掉"

def test_sources_are_scoped(monkeypatch, tmp_path):
    """同一主题名在不同 scope 下互不可见 —— 评测沙箱靠这个隔离。"""
    _patch(monkeypatch, tmp_path)
    M.save_topic_sources("黑洞", ["https://prod.example/1"])
    M.save_topic_sources("黑洞", ["https://sandbox.example/1"], scope="memq_x")

    assert M.load_topic_sources("黑洞")[0] == ["https://prod.example/1"]
    assert M.load_topic_sources("黑洞", scope="memq_x")[0] == ["https://sandbox.example/1"]

def test_purge_scope_leaves_other_scopes_alone(monkeypatch, tmp_path):
    """沙箱 teardown 按 scope 整片删 —— 不能顺手把生产的也删了。"""
    _patch(monkeypatch, tmp_path)
    M.save_topic_sources("黑洞", ["https://prod.example/1"])
    M.save_topic_sources("卡尔·萨根", ["https://fixture.example/1"], scope="memq_run1")

    assert M.purge_scope_sources("memq_run1") == 1
    assert M.load_topic_sources("卡尔·萨根", scope="memq_run1") == ([], 0.0)
    assert M.load_topic_sources("黑洞")[0] == ["https://prod.example/1"], "误删了生产作用域"

# ── 读：顶层一份，条目里没有 ──────────────────────────────────────────────

def _row(mid, topic, text, sources, created):
    return {"id": mid, "text": text,
            "metadata": {"topic": topic, "sources": sources, "created_at": created}}

def test_list_by_topic_returns_topic_sources_and_strips_rows(monkeypatch, tmp_path):
    """顶层给一份 sources，条目里**不带** —— 前端因此不可能再渲染出逐条重复。"""
    _patch(monkeypatch, tmp_path, rows=[
        _row("a", "木星", "事实一", ["https://old.example/x"], "2026-01-01T00:00:00+00:00"),
        _row("b", "木星", "事实二", [], "2026-01-02T00:00:00+00:00"),
    ])
    M.save_topic_sources("木星", ["https://new.example/1"])

    d = M.list_by_topic("木星")
    assert d["sources"] == ["https://new.example/1"]
    assert len(d["memories"]) == 2
    for m in d["memories"]:
        assert "sources" not in m, f"条目上还带着 sources: {m}"
        assert "topic" not in m, "按主题查时条目再带一遍 topic 是冗余"

def test_fallback_uses_newest_row_for_legacy_data(monkeypatch, tmp_path):
    """表里没有这个主题（历史数据）→ 回退到那些行的来源。

    不回退的话已有来源的记忆会在界面上消失 —— "来源冗余"变成"来源没了"，是更糟的回归。
    取 `created_at` **最新那一行**而不取并集：并集会把不同世代的来源混成一坨。
    """
    _patch(monkeypatch, tmp_path, rows=[
        _row("a", "旧主题", "旧事实", ["https://old.example/1"], "2026-01-01T00:00:00+00:00"),
        _row("b", "旧主题", "新事实", ["https://new.example/1"], "2026-06-01T00:00:00+00:00"),
    ])
    d = M.list_by_topic("旧主题")
    assert d["sources"] == ["https://new.example/1"], "没有回退到最新一行的来源"
    assert d["sources_stale"] is False, "回退来的就是这批事实自己的来源，不算历史"

def test_stale_flag_when_memories_are_newer_than_sources(monkeypatch, tmp_path):
    """来源比最新一条记忆还旧 → 之后又追加过记忆，那一轮没列出来源；此时不能假装它覆盖了
    全部事实 —— 这正是 creator 路径"追加不替换"（`multiagent._write_items` 不删旧）的真实状态。
    """
    import time
    _patch(monkeypatch, tmp_path, rows=[
        _row("a", "主题", "后来才写的事实", [], "2099-01-01T00:00:00+00:00"),
    ])
    conn = M._get_topic_db()
    conn.execute("REPLACE INTO topic_sources (scope, topic, sources, updated_at) VALUES (?,?,?,?)",
                 (M.COLLECTION, "主题", '["https://old.example/1"]', time.time() - 86400))
    conn.commit()
    conn.close()

    d = M.list_by_topic("主题")
    assert d["sources"] == ["https://old.example/1"]      # 来源还在，没丢
    assert d["sources_stale"] is True, "记忆比来源新，却没标成历史来源"

# ── 删：来源行跟着主题一起走 ──────────────────────────────────────────────

def test_delete_removes_topic_sources(monkeypatch, tmp_path):
    """不删的话会留下孤儿行：下次有同名主题写进来会"继承"上一世的出处。"""
    _patch(monkeypatch, tmp_path)
    monkeypatch.setattr(M.store, "delete_by_expr", lambda _c, _n, _e: 3)
    M.save_topic_sources("会被删的主题", ["https://a.example/1"])

    M.delete_research("会被删的主题")
    assert M.load_topic_sources("会被删的主题") == ([], 0.0)

# ── 沙箱：teardown 必须清掉它写下的来源行 ────────────────────────────────

def test_sandbox_cleans_its_own_scope(monkeypatch, tmp_path):
    """`sandbox()` 只换 memory.COLLECTION，而来源表**没有集合维度** —— 不显式清的话 fixture
    的主题会以 fixture 的 URL 留在生产库里，而"黑洞事件视界""卡尔·萨根"恰恰是真人会问的话题。
    """
    from starforge.eval.memquality import sandbox
    _patch(monkeypatch, tmp_path)
    monkeypatch.setattr(M.store, "drop_collection", lambda _n: None, raising=False)

    with sandbox("memq_test_scope") as SM:
        assert SM.COLLECTION == "memq_test_scope"
        SM.save_topic_sources("卡尔·萨根", ["https://fixture.example/1"])
        # 沙箱内可见，生产作用域里看不到
        assert SM.load_topic_sources("卡尔·萨根")[0] == ["https://fixture.example/1"]
        assert M.load_topic_sources("卡尔·萨根", scope=M.store.COLLECTION_DEFAULT) == ([], 0.0)

    assert M.COLLECTION == M.store.COLLECTION_DEFAULT, "沙箱没还原集合名"
    assert M.load_topic_sources("卡尔·萨根", scope="memq_test_scope") == ([], 0.0), \
        "沙箱 teardown 没清掉自己写的来源行"

def test_sandbox_resets_mem0_instance_both_ways(monkeypatch, tmp_path):
    """沙箱**进和出**都必须重置 mem0 实例 —— 这是最高危的失败模式。

    `Memory` 构造时就把 `collection_name` 固定下来了，只改 `M.COLLECTION` 这个模块级
    变量**对它无效**。不重置的后果不是报错，而是每次写入都落到**生产集合**上。
    """
    from starforge.eval.memquality import sandbox

    _patch(monkeypatch, tmp_path)
    calls = {"n": 0}
    real = M.reset_memory

    def counting_reset():
        calls["n"] += 1
        real()

    monkeypatch.setattr(M, "reset_memory", counting_reset)

    with sandbox("memq_reset_probe"):
        assert calls["n"] >= 1, "进沙箱没重置 mem0 实例 —— 写入会落到生产集合"
    assert calls["n"] >= 2, "出沙箱没重置 mem0 实例 —— 之后所有写入仍指着沙箱集合"
