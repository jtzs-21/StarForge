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


# ── 缺陷 7：决策节点解析失败时**静默消失或直接抛错** ────────────────────────
# 2026-09-12 盘点：四处"决策 LLM 返回什么就 json.loads 什么"的调用点里，
# 生产侧用的是脆弱实现（只剥围栏），而**同一个名字**在评分器里是健壮实现。
# 模型在 JSON 后多写一句话 → NameError/JSONDecodeError/KeyError 三种死法。
# 现在统一走 starforge.textutil.extract_json（返回 dict | None），调用方各自兜底。
# 下面锁的是**兜底行为本身**：解析不出来时该怎么办，是每个节点的语义决定，不是解析器的。

def test_supervisor_falls_back_to_chat_on_unparseable(monkeypatch):
    """路由判定解析不出来 → chat，不是 KeyError 中断整轮问答。"""
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM("我觉得这个问题应该走研究。"))
    out = MA.supervisor_node(MA.AgentState(request="木星大红斑是什么"))
    assert out["next"] == "chat", f"未兜底: {out}"


def test_supervisor_rejects_route_outside_map(monkeypatch):
    """模型编出一个不存在的路由 → 回落 chat，而不是让图上取不到节点名。"""
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM('{"next": "astrology"}'))
    out = MA.supervisor_node(MA.AgentState(request="帮我算命"))
    assert out["next"] == "chat", f"非法路由未被拦: {out}"
    assert out["next"] in MA._SUPERVISOR_ROUTES


def test_memory_postprocess_skips_on_unparseable(monkeypatch):
    """记忆决策解析不出来 → skip。

    **保守方向不能反过来**：写错（把寒暄/时效内容存进长期记忆）比漏写难发现得多，
    漏写至少还能在日志里看见（这正是本次新加的 [memory] 决策不沉淀 日志）。
    """
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM("我不确定该不该存。"))
    out = MA.memory_postprocess_node(MA.AgentState(request="今晚天气怎么样"))
    assert out["save_type"] == "skip", f"未兜底: {out}"
    assert MA.route_after_memory_postprocess(
        MA.AgentState(save_type=out["save_type"])) == "__end__"


def test_llm_working_memory_raises_so_caller_falls_back(monkeypatch):
    """工作记忆解析不出来 → 抛 ValueError，由 _working_memory_worker 转规则更新。

    这里**不能**自己吞掉返回空 dict：空 summary 会被当成"这轮没有可记的"存进去，
    把已有的工作记忆清空。抛出去才能走到 _rule_working_memory。
    """
    import pytest
    monkeypatch.setattr(MA, "_build_llm", lambda: _FakeLLM("没有 JSON。"))
    with pytest.raises(ValueError):
        MA._llm_working_memory({"summary": "之前", "open_topics": []}, "问", "答")


# ── 缺陷 2（已随模块删除）：memory_save 从不传 sources ─────────────────────
# `starforge/tools/memory_tools.py` 是 mem0 时代的工具封装，**没有任何代码注册它**
# （agents.py 只挂 nasa/observe/web 三组工具），只有本文件为它写了这条测试——
# 一个测试养着一段够不着的生产代码。2026-09-12 一并删除。
# 它守的那个回归（sources 没传下去）在**活路径**上另有测试：
# see `tests/test_memory_persist.py::test_creator_worker_forwards_harvested_sources`。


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
