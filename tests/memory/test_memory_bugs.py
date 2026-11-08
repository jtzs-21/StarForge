"""记忆链路已定位缺陷的回归测试（全部离线，假对象替掉 LLM / Milvus / Redis）。"""

import asyncio
import json

import starforge.orchestration.multiagent as MA

# ── 缺陷 1：memory_postprocess 生成的 topic 被丢弃 ─────────────────────────

class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.schema = None

    def invoke(self, _prompt):
        return type("R", (), {"content": self.payload})()

    def with_structured_output(self, schema, **_kw):
        self.schema = schema
        return self

    async def ainvoke(self, _prompt):
        # 节点走 with_structured_output：把脚本里的 JSON 按 schema 校验
        return self.schema.model_validate(json.loads(self.payload))

def test_memory_postprocess_returns_topic(monkeypatch):
    """LLM 给的 topic 必须透传（丢了下游会现编主题，缓存失效/删除都漏）。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM(
        '{"save_type":"new","topic":"木星大红斑","profiles":[]}'))
    state = MA.AgentState(request="木星大红斑是什么", answer="它是一个反气旋风暴")
    out = asyncio.run(MA.memory_postprocess_node(state))
    assert out.get("topic") == "木星大红斑", f"topic 被丢弃了: {out}"

def test_agent_state_has_topic_field():
    assert "topic" in MA.AgentState.model_fields

# ── 缺陷 7：决策节点解析失败时**静默消失或直接抛错** ────────────────────────
# 2026-09-12 盘点：四处"决策 LLM 返回什么就 json.loads 什么"的调用点里，
# 生产侧用的是脆弱实现（只剥围栏），而**同一个名字**在评分器里是健壮实现。
# 模型在 JSON 后多写一句话 → NameError/JSONDecodeError/KeyError 三种死法。
# 现在统一走 starforge.core.textutil.extract_json（返回 dict | None），调用方各自兜底。
# 下面锁的是**兜底行为本身**：解析不出来时该怎么办，是每个节点的语义决定，不是解析器的。

def test_team_falls_back_to_chat_when_nothing_was_handed_off():
    """总指挥一个专家都没派 → next 回落 chat，而不是让图上取不到节点名。"""
    from langchain_core.messages import AIMessage

    # 还原不出任何交接回执 → 空轨迹（team_node 见到空轨迹就回落 chat）
    assert MA._read_transcript([AIMessage(content="我觉得这个问题应该走研究。")]) == []
    # 映射表里查不到的名字也要有兜底，不能抛 KeyError
    assert MA._WORKER_ROUTE.get("", "chat") == "chat"


def test_every_worker_maps_to_a_known_route():
    """worker 名 → 路由标签必须一一对应且取值合法。"""
    assert set(MA._TEAM_WORKERS) == set(MA._WORKER_ROUTE)
    assert set(MA._WORKER_ROUTE.values()) == {
        "research", "teach", "person", "observe", "data", "chat", "refuse"}

def test_memory_postprocess_skips_on_unparseable(monkeypatch):
    """解析不出记忆决策时 skip（保守方向不能反过来）。"""
    monkeypatch.setattr(MA, "_build_llm", lambda *a, **kw: _FakeLLM("我不确定该不该存。"))
    out = asyncio.run(MA.memory_postprocess_node(MA.AgentState(request="今晚天气怎么样")))
    assert out["save_type"] == "skip", f"未兜底: {out}"
    assert MA.route_after_memory_postprocess(
        MA.AgentState(save_type=out["save_type"])) == "__end__"

# ── 缺陷 4：检索参数与降级行为 ─────────────────────────────────────────────
# `Memory.search()` 的参数名是 `top_k`，而它**仍有 `**kwargs`** —— 传 `limit=` 不会
# 报错，只会被静默吞掉，"超量召回"那行代码从未生效。
# BM25 融合发生在 mem0 内部（它自己调 `keyword_search` 做稀疏路），所以不存在"两路各
# 调一次"可供断言 —— 这里锁的是参数正确性与降级行为。

def _cand(text, cosine=0.9, topic="木星", created_at="", sparse_rank=None, rrf=0.03):
    """一条混合召回候选（与 `retrieval.hybrid_recall` 的返回形状一致）。"""
    return {"id": text, "text": text, "topic": topic, "created_at": created_at,
            "metadata": {"topic": topic}, "cosine": cosine,
            "sparse_rank": sparse_rank, "rank_score": rrf}


def _recall_patch(monkeypatch, rows=None, raises=None):
    """把混合召回换成假实现，并绕过缓存与主题来源表。"""
    import starforge.sources.memory as M
    calls: list[dict] = []

    def fake(query, *, user_id, recall_n):
        calls.append({"query": query, "user_id": user_id, "recall_n": recall_n})
        if raises:
            raise raises
        return [dict(r) for r in (rows or [])]

    monkeypatch.setattr(M, "hybrid_recall", fake)
    monkeypatch.setattr(M, "cache_get", lambda k: None)
    monkeypatch.setattr(M, "cache_set", lambda *a, **k: None)
    monkeypatch.setattr(M, "load_topic_sources", lambda _t: ([], 0.0))
    return M, calls


def test_search_recalls_wider_than_limit(monkeypatch):
    """召回要按 limit 放大（RRF 需要余量），并且必须带用户隔离。"""
    M, calls = _recall_patch(monkeypatch)
    M.search_research("木星大红斑", limit=5, user_id="u1")

    assert len(calls) == 1, f"应当只召回一次: {calls}"
    assert calls[0]["recall_n"] == max(5 * 4, M.RECALL_N), calls
    assert calls[0]["user_id"] == "u1", f"没带用户隔离: {calls}"


def test_search_retries_before_giving_up(monkeypatch):
    """检索要重试 3 次才放弃（防网络抖动误判成"无记忆"）。"""
    import starforge.sources.retrieval as R
    monkeypatch.setattr(R, "_embed", lambda q: [0.1] * 4)
    monkeypatch.setattr(R.time, "sleep", lambda _s: None)
    attempts: list = []

    class _Client:
        def hybrid_search(self, **_kw):
            attempts.append("hybrid")
            raise RuntimeError("抖动")

        def search(self, **_kw):
            attempts.append("search")
            raise RuntimeError("抖动")

    monkeypatch.setattr(R.store, "get_client", lambda: _Client())
    R.hybrid_recall("木星", user_id="u1", recall_n=5)   # 两路都失败也不该往外抛

    # 形状（对齐源项目）：hybrid_search 重试 3 次 → 退回纯 BM25 又重试 3 次
    assert attempts.count("hybrid") == 3, f"混合检索该重试 3 次: {attempts}"
    assert attempts.count("search") == 3, f"退回 BM25 也该重试 3 次: {attempts}"


def test_search_degrades_to_empty_when_recall_raises(monkeypatch):
    """召回层抛异常时必须降级为"无记忆"，**绝不能把异常抛进问答路径**。"""
    M, _ = _recall_patch(monkeypatch, raises=RuntimeError("Milvus 挂了"))
    assert M.search_research("木星大红斑", user_id="u1") == []


def test_search_drops_hits_below_min_score(monkeypatch):
    """低于 min_score 的命中必须丢掉 —— 它是"记忆已覆盖→不联网"那道闸的输入。"""
    M, _ = _recall_patch(monkeypatch, rows=[_cand("相关的", cosine=0.9),
                                            _cand("不相关的", cosine=0.4)])
    out = M.search_research("木星大红斑", min_score=0.75, user_id="u1")
    assert [o["entity"]["text"] for o in out] == ["相关的"], out
    assert out[0]["entity"]["semantic_score"] == 0.9


def test_lexical_only_hits_are_not_cut_by_rank(monkeypatch):
    """纯词面命中（稠密没进）**照样送进 rerank** —— 噪音由重排阈值切，不按名次硬砍。

    这条钉的是"照搬源项目"：`embkb/retrieval` 里没有任何"纯词面只收前几名"的逻辑，
    score=None 的行照样进 rerank。自作主张加名次砍削会误杀精确术语命中。
    """
    M, _ = _recall_patch(monkeypatch, rows=[
        _cand("BM25 精确命中", cosine=None, rrf=0.02),
        _cand("BM25 长尾", cosine=None, rrf=0.01)])
    out = M.search_research("GRS 风速 680", min_score=0.75, user_id="u1")
    assert [o["entity"]["text"] for o in out] == ["BM25 精确命中", "BM25 长尾"], out


# ── 缺陷 5：检索缓存键不含 user_id ─────────────────────────────────────────

def test_search_cache_key_includes_user_id(monkeypatch):
    """缓存键必须含 user_id —— 同一个 query 在不同身份下结果不同，不该共用缓存。"""
    import starforge.sources.memory as M
    keys = []

    monkeypatch.setattr(M, "hybrid_recall", lambda q, **kw: [])
    monkeypatch.setattr(M, "cache_get", lambda k: keys.append(k) or None)
    monkeypatch.setattr(M, "cache_set", lambda k, *a, **kw: keys.append(k))

    M.search_research("同一句话", user_id="alice")
    M.search_research("同一句话", user_id="bob")
    assert len(set(keys)) == 2, f"两个用户的缓存键相同: {keys}"

# ── 缺陷 6：delete_research 把 topic 直接拼进 Milvus filter ────────────────

def test_delete_research_escapes_quotes(monkeypatch, tmp_path):
    """删除的 filter 表达式要转义 topic 里的双引号。"""
    import starforge.sources.memory as M
    # 删除现在会推进知识版本（写 SQLite），必须指到临时库，不能碰真实数据
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "mem.db")
    seen = {}

    class _Client:
        def has_collection(self, _):
            return True

        def delete(self, **kw):
            seen.update(kw)
            return {"delete_count": 0}

    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    M.delete_research('正常主题" or metadata["topic"] == "别的东西')
    flt = seen.get("filter", "")
    # 表达式里的字面量引号必须被转义/剔除，不能让 topic 内容改变表达式结构
    assert flt.count('"') % 2 == 0, f"引号数不成对，表达式被撑破: {flt}"
    assert "别的东西" not in flt or "\\\"" in flt or "'" in flt, f"topic 逃逸出字面量: {flt}"


# ── 缺陷 8：不带时区的 created_at 让时间衰减静默失效 ────────────────────────
# 「2026-07-25」这种值以前直接与 aware 的 now 相减 → TypeError → 被 except 吞成
# 0 天 → 超期记忆被当成"刚刚写入"，降权从未生效。

def _iso(days_ago: float, *, naive: bool = False) -> str:
    from datetime import datetime, timedelta, timezone
    dt = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return (dt.replace(tzinfo=None) if naive else dt).isoformat()


def test_age_days_accepts_naive_timestamp():
    """不带时区按 UTC 解释，而不是返回 0（返回 0 等于"刚写入"）。"""
    import starforge.sources.memory as M
    age = M._age_days(_iso(3, naive=True))
    assert 2.5 < age < 3.5, f"不带时区的时间没被按 UTC 解释: {age}"


def test_age_days_accepts_z_suffix():
    import starforge.sources.memory as M
    age = M._age_days(_iso(2).replace("+00:00", "Z"))
    assert 1.5 < age < 2.5, age


def test_age_days_never_returns_negative():
    """时钟漂移造出的"未来"时间不能是负数 —— 负天数会让衰减判定整个失效。"""
    import starforge.sources.memory as M
    assert M._age_days(_iso(-3)) == 0.0


def test_age_days_tolerates_garbage():
    import starforge.sources.memory as M
    assert M._age_days("不是时间") == 0.0
    assert M._age_days(None) == 0.0
    assert M._age_days(1750000000) == 0.0


def test_search_decays_naive_created_at(monkeypatch):
    """200 天前、时间戳没带时区的记忆必须被降权到阈值以下。

    修复前 age 恒为 0 → 0.9 分原样返回，等于"老记忆永远是新鲜的"。
    """
    M, _ = _recall_patch(monkeypatch, rows=[
        _cand("老结论", cosine=0.9, created_at=_iso(200, naive=True))])

    assert M.search_research("木星大红斑", min_score=0.75, user_id="u1") == []


def test_search_keeps_recent_naive_created_at(monkeypatch):
    """刚刚写入、同样不带时区的记忆不能被误伤。"""
    M, _ = _recall_patch(monkeypatch, rows=[
        _cand("新结论", cosine=0.9, created_at=_iso(1, naive=True))])

    out = M.search_research("木星大红斑", min_score=0.75, user_id="u1")
    assert len(out) == 1 and out[0]["entity"]["text"] == "新结论", out
