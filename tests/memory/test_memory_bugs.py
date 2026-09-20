"""记忆链路已定位的缺陷：全部离线，用假对象替掉 LLM / Milvus / Redis；
每条测试都对应一个"用户能观察到"的后果。
"""

import asyncio
import starforge.orchestration.multiagent as MA

# ── 缺陷 1：memory_postprocess 生成的 topic 被丢弃 ─────────────────────────

class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    def invoke(self, _prompt):
        return type("R", (), {"content": self.payload})()

    async def ainvoke(self, _prompt):
        # 节点现在是 async、走 ainvoke（主图统一成异步之后）
        return self.invoke(_prompt)

def test_memory_postprocess_returns_topic(monkeypatch):
    """LLM 已经在 JSON 里给了 topic，节点却只返回 save_type/profiles —— 白算：
    memory_creator 拿不到主题，只能让下游 LLM 现编一个，同一话题每次生成不同 topic，
    按主题失效缓存/删除都会漏。
    """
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
    """总指挥一个专家都没派 → next 回落 chat，而不是让图上取不到节点名。

    它的职责从"输出一个 JSON 路由"变成了"调交接工具"，但**兜底方向必须一样**：
    认不出任何交接时给一个合法路由，别让整轮问答中断。
    """
    from langchain_core.messages import AIMessage

    # 还原不出任何交接回执 → 空轨迹（team_node 见到空轨迹就回落 chat）
    assert MA._read_transcript([AIMessage(content="我觉得这个问题应该走研究。")]) == []
    # 映射表里查不到的名字也要有兜底，不能抛 KeyError
    assert MA._WORKER_ROUTE.get("", "chat") == "chat"


def test_every_worker_maps_to_a_known_route():
    """worker 名 → 路由标签必须一一对应且取值合法。

    漏一个 worker：那一路的评测路由断言读到空串；多一个路由标签：说明映射表与
    实际挂上去的 worker 分了叉。
    """
    assert set(MA._TEAM_WORKERS) == set(MA._WORKER_ROUTE)
    assert set(MA._WORKER_ROUTE.values()) == {
        "research", "teach", "person", "observe", "data", "chat", "refuse"}

def test_memory_postprocess_skips_on_unparseable(monkeypatch):
    """记忆决策解析不出来 → skip —— 保守方向不能反过来：写错（把寒暄/时效内容存进长期
    记忆）比漏写难发现得多，漏写至少能在日志里看见（`[memory] 决策不沉淀` 那条日志的用处）。
    """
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

class _FakeMem:
    """假 mem0 `Memory`：记录 `search()` 收到的参数，返回预设结果。"""

    def __init__(self, results=None, raises=None):
        self.calls = []
        self._results, self._raises = results or [], raises

    def search(self, query, **kw):
        self.calls.append({"query": query, **kw})
        if self._raises:
            raise self._raises
        return {"results": self._results}

def _search_patch(monkeypatch, fake):
    """把这个假 Memory 接到 search_research 上，并绕过缓存。"""
    import starforge.sources.memory as M
    monkeypatch.setattr(M, "_get_memory", lambda: fake)
    monkeypatch.setattr(M, "cache_get", lambda k: None)
    monkeypatch.setattr(M, "cache_set", lambda *a, **k: None)
    return M

def test_search_uses_top_k_not_limit(monkeypatch):
    """必须用 `top_k=` 而不是 `limit=` —— 后者会被 kwargs 静默吞掉；
    filters 必须带 user_id，否则跨身份串记忆。
    """
    fake = _FakeMem()
    M = _search_patch(monkeypatch, fake)
    M.search_research("木星大红斑", limit=5, user_id="u1")

    assert len(fake.calls) == 1, f"应当只查一次: {fake.calls}"
    call = fake.calls[0]
    assert "top_k" in call, f"没用 top_k（limit= 会被静默吞掉）: {call}"
    # 超量召回的倍数沿用原版的 `max(limit * 3, 10)`
    assert call["top_k"] == max(5 * 3, 10), f"top_k 的余量与原版不一致: {call}"
    assert call.get("filters") == {"user_id": "u1"}, f"没带用户隔离: {call}"
    assert call.get("explain") is True, "explain=True 才拿得到 score_details.semantic_score"

def test_search_retries_before_giving_up(monkeypatch):
    """检索必须重试 3 次才降级为空 —— 网络抖动（连 embedding / 向量库偶发失败）时直接
    放弃，会让本来能答的问答退化成"没有记忆"（进而去联网）；重试是廉价的。
    """
    fake = _FakeMem(raises=RuntimeError("抖动"))
    M = _search_patch(monkeypatch, fake)
    monkeypatch.setattr(M.time, "sleep", lambda _s: None)   # 别真等 4 秒
    assert M.search_research("木星大红斑", user_id="u1") == []
    assert len(fake.calls) == 3, f"应当重试 3 次，实际 {len(fake.calls)} 次"

def test_search_degrades_to_empty_when_mem0_raises(monkeypatch):
    """检索层抛异常时必须降级为"无记忆"，**绝不能把异常抛进问答路径**。

    检索不到记忆会走联网兜底，空结果安全；抛异常会让整次问答失败 —— 记忆只是增强。
    """
    fake = _FakeMem(raises=RuntimeError("Milvus 挂了"))
    M = _search_patch(monkeypatch, fake)
    assert M.search_research("木星大红斑", user_id="u1") == []

def test_search_drops_hits_below_min_score(monkeypatch):
    """低于 min_score 的命中必须丢掉 —— 它是"记忆已覆盖→不联网"那道闸的输入。

    阈值松掉的后果不是"多召回一点"，而是**弱相关记忆被当成已覆盖，agent 从此不联网、
    一直答旧数据**；score 在 COSINE 度量下就是原始余弦（`milvus.py:195-198`），沿用 0.75 即可。
    """
    fake = _FakeMem(results=[
        {"id": "a", "memory": "相关的", "score": 0.9, "metadata": {"topic": "木星"},
         "score_details": {"semantic_score": 0.9}},
        {"id": "b", "memory": "不相关的", "score": 0.4, "metadata": {"topic": "木星"},
         "score_details": {"semantic_score": 0.4}},
    ])
    M = _search_patch(monkeypatch, fake)
    out = M.search_research("木星大红斑", min_score=0.75, user_id="u1")
    assert [o["entity"]["text"] for o in out] == ["相关的"], out
    assert out[0]["entity"]["semantic_score"] == 0.9

# ── 缺陷 5：检索缓存键不含 user_id ─────────────────────────────────────────

def test_search_cache_key_includes_user_id(monkeypatch):
    """缓存键必须含 user_id —— 同一个 query 在不同身份下结果不同，不该共用缓存。

    这条**必须把 `_get_memory` 也换掉**：不换的话 `search_research` 会去构造真的
    mem0、连真的 Milvus，然后在异常降级里"通过" —— 靠失败路径变绿的测试其实什么都没测。
    """
    import starforge.sources.memory as M
    keys = []

    monkeypatch.setattr(M, "_get_memory", lambda: _FakeMem())
    monkeypatch.setattr(M, "cache_get", lambda k: keys.append(k) or None)
    monkeypatch.setattr(M, "cache_set", lambda k, *a, **kw: keys.append(k))

    M.search_research("同一句话", user_id="alice")
    M.search_research("同一句话", user_id="bob")
    assert len(set(keys)) == 2, f"两个用户的缓存键相同: {keys}"

# ── 缺陷 6：delete_research 把 topic 直接拼进 Milvus filter ────────────────

def test_delete_research_escapes_quotes(monkeypatch):
    """`filter=f'metadata["topic"] == "{topic}"'` —— topic 里的双引号会截断表达式；
    构造得当还能让 filter 匹配到别的主题，删错数据。
    """
    import starforge.sources.memory as M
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
