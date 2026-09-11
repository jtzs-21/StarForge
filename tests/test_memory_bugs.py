"""记忆链路已定位的缺陷（全部离线，用假对象替掉 LLM / Milvus / Redis）。

这些是 2026-09-11 代码盘点时逐行核对出来的真实缺陷，不是假想：
每条测试都对应一个"用户能观察到"的后果。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import starforge.multiagent as MA  # noqa: E402


# ── 缺陷 1：memory_postprocess 生成的 topic 被丢弃 ─────────────────────────

class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    def invoke(self, _prompt):
        return type("R", (), {"content": self.payload})()


def test_memory_postprocess_returns_topic(monkeypatch):
    """LLM 已经在 JSON 里给了 topic，节点却只返回 save_type/profiles —— 白算。

    后果：memory_creator 拿不到主题，只能让下游 LLM 现编一个，
    同一个话题每次生成不同 topic，按主题失效缓存/删除都会漏。
    """
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM(
        '{"save_type":"new","topic":"木星大红斑","profiles":[]}'))
    state = MA.AgentState(request="木星大红斑是什么", answer="它是一个反气旋风暴")
    out = MA.memory_postprocess_node(state)
    assert out.get("topic") == "木星大红斑", f"topic 被丢弃了: {out}"


def test_agent_state_has_topic_field():
    assert "topic" in MA.AgentState.model_fields


# ── 缺陷 2：memory_save 从不传 sources ─────────────────────────────────────

def test_memory_save_forwards_sources(monkeypatch):
    """实测 142 条记忆里 130 条的 sources 为空 —— 因为工具签名里根本没这个参数。

    后果：回答里明明有「## 📚 来源」，记忆库却永远查不到出处。
    """
    import starforge.tools.memory_tools as MT
    seen = {}
    monkeypatch.setattr(MT, "save_research",
                        lambda topic, content, **kw: seen.update(topic=topic, **kw))
    MT.memory_save.invoke({"content": "正文", "topic": "黑洞",
                           "sources": ["https://a.com/x"]})
    assert seen.get("sources") == ["https://a.com/x"], f"sources 没传下去: {seen}"


# ── 缺陷 4：旧 mem0 的 `limit=` 被 kwargs 吞掉 ─────────────────────────────
# 该缺陷随 mem0 一起消失了（2026-09-11 改为直连 Milvus），原测试删除。
# 取而代之的是下面这条：检索必须**同时走语义与中文 BM25 两路**——
# 只走语义就退回了修复前的状态（中文关键词命中为零）。

def test_search_uses_both_dense_and_sparse(monkeypatch):
    import starforge.memory as M
    import starforge.store as S
    calls = []

    class _Client:
        def has_collection(self, _):
            return True

    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    monkeypatch.setattr(M, "cache_get", lambda k: None)
    monkeypatch.setattr(M, "cache_set", lambda *a, **k: None)
    monkeypatch.setattr(M.store, "embed", lambda q: [0.1] * 1024)
    monkeypatch.setattr(M.store, "search_dense",
                        lambda *a, **k: calls.append("dense") or [])
    monkeypatch.setattr(M.store, "search_sparse",
                        lambda *a, **k: calls.append("sparse") or [])
    M.search_research("木星大红斑", user_id="u1")
    assert "dense" in calls and "sparse" in calls, f"只走了一路: {calls}"


def test_search_degrades_to_dense_when_bm25_fails(monkeypatch):
    """BM25 不可用时退化为纯语义，**绝不退化为零召回**。"""
    import starforge.memory as M

    class _Client:
        def has_collection(self, _):
            return True

    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    monkeypatch.setattr(M, "cache_get", lambda k: None)
    monkeypatch.setattr(M, "cache_set", lambda *a, **k: None)
    monkeypatch.setattr(M.store, "embed", lambda q: [0.1] * 1024)
    monkeypatch.setattr(M.store, "search_dense", lambda *a, **k: [
        {"id": "x", "distance": 0.9,
         "entity": {"text": "木星大红斑是反气旋风暴", "metadata": {"topic": "木星"}}}])

    def boom(*a, **k):
        raise RuntimeError("analyzer 挂了")
    monkeypatch.setattr(M.store, "search_sparse", boom)

    out = M.search_research("木星大红斑", user_id="u1")
    assert out and out[0]["entity"]["text"].startswith("木星大红斑"), "BM25 挂了就一条不返回了"


def test_keyword_rescue_is_off_by_default():
    """关键词救援默认关闭，且这是**有意的**，不是忘了开。

    实测反例：「今晚能看到什么」把一条黑洞记忆捞了进来（BM25 命中"看到"这个
    常用词），而这条查询的正确答案是"没有相关记忆"——救援凭空造出相关性。
    打开它必须先做量化对比（eval/mem_run.py），所以这里锁住默认值。
    """
    import starforge.memory as M
    assert M.RESCUE_BY_KEYWORD is False, "关键词救援被打开了——必须先有量化对比数据"


# ── 缺陷 5：检索缓存键不含 user_id ─────────────────────────────────────────

def test_search_cache_key_includes_user_id(monkeypatch):
    """缓存键必须含 user_id —— 同一个 query 在不同身份下结果不同，不该共用缓存。"""
    import starforge.memory as M
    keys = []

    class _Client:
        def has_collection(self, _):
            return True

    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    monkeypatch.setattr(M.store, "embed", lambda q: [0.1] * 1024)
    monkeypatch.setattr(M.store, "search_dense", lambda *a, **k: [])
    monkeypatch.setattr(M.store, "search_sparse", lambda *a, **k: [])
    monkeypatch.setattr(M, "cache_get", lambda k: keys.append(k) or None)
    monkeypatch.setattr(M, "cache_set", lambda k, *a, **kw: keys.append(k))

    M.search_research("同一句话", user_id="alice")
    M.search_research("同一句话", user_id="bob")
    assert len(set(keys)) == 2, f"两个用户的缓存键相同: {keys}"


# ── 缺陷 6：delete_research 把 topic 直接拼进 Milvus filter ────────────────

def test_delete_research_escapes_quotes(monkeypatch):
    """`filter=f'metadata["topic"] == "{topic}"'` —— topic 里的双引号会截断表达式。

    这不只是报错：构造得当可以让 filter 匹配到别的主题，删错数据。
    """
    import starforge.memory as M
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
