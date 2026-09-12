"""跨会话工作记忆（全部离线，用临时 DB，不碰生产库）。

它补的是这个洞：会话 A 聊完木星大红斑，用户在会话 B 问"那它会消失吗"——
原句里没有"木星"两个字，语义检索必然命不中，thread 级摘要又按会话隔离。
工作记忆无条件注入，所以**它必须不会因为任何异常而中断问答**。
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402
import starforge.memory as M  # noqa: E402


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """把 DB_PATH 指向临时文件，避免测试写进生产 starforge_memory.db。"""
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "wm.db")
    return tmp_path / "wm.db"


def test_empty_when_absent(tmp_db):
    wm = M.load_working_memory("nobody")
    assert wm == {"summary": "", "open_topics": [], "updated_at": 0.0}


def test_roundtrip(tmp_db):
    M.save_working_memory("用户在研究木星大红斑的寿命", ["木星大红斑是否会消失"], user_id="u1")
    wm = M.load_working_memory("u1")
    assert wm["summary"] == "用户在研究木星大红斑的寿命"
    assert wm["open_topics"] == ["木星大红斑是否会消失"]
    assert wm["updated_at"] > 0


def test_save_is_overwrite_not_append(tmp_db):
    """工作记忆是覆盖式整体更新，不是追加——否则会越滚越长。"""
    M.save_working_memory("第一次", ["A"], user_id="u1")
    M.save_working_memory("第二次", ["B"], user_id="u1")
    wm = M.load_working_memory("u1")
    assert wm["summary"] == "第二次" and wm["open_topics"] == ["B"]


def test_isolated_per_user(tmp_db):
    M.save_working_memory("alice 的", ["A"], user_id="alice")
    M.save_working_memory("bob 的", ["B"], user_id="bob")
    assert M.load_working_memory("alice")["summary"] == "alice 的"
    assert M.load_working_memory("bob")["open_topics"] == ["B"]


def test_corrupt_topics_json_does_not_raise(tmp_db):
    """open_topics 存的是 JSON 字符串，手改坏或旧格式不能让读取崩掉。"""
    conn = sqlite3.connect(str(tmp_db))
    conn.execute("""CREATE TABLE IF NOT EXISTS working_memory (
        user_id TEXT PRIMARY KEY, summary TEXT NOT NULL DEFAULT '',
        open_topics TEXT NOT NULL DEFAULT '[]', updated_at REAL NOT NULL DEFAULT 0)""")
    conn.execute("INSERT INTO working_memory VALUES (?,?,?,?)", ("u1", "摘要", "这不是JSON", 1.0))
    conn.commit()
    conn.close()
    wm = M.load_working_memory("u1")
    assert wm["summary"] == "摘要" and wm["open_topics"] == []


def test_load_never_raises_on_db_error(monkeypatch):
    """读工作记忆失败必须降级为空值，绝不抛——它只是上下文增强，
    坏了不该让整个问答中断。"""
    def boom():
        raise sqlite3.OperationalError("库锁住了")
    monkeypatch.setattr(M, "_get_working_db", boom)
    assert M.load_working_memory("u1") == {"summary": "", "open_topics": [], "updated_at": 0.0}


# ── 注入格式 ───────────────────────────────────────────────────────────────

def test_format_empty_returns_empty_string():
    """空工作记忆不该注入——否则每轮 prompt 里多一段空壳。"""
    assert M.format_working_memory(None) == ""
    assert M.format_working_memory({}) == ""
    assert M.format_working_memory({"summary": "", "open_topics": []}) == ""


def test_format_includes_summary_and_topics():
    out = M.format_working_memory({"summary": "在聊木星大红斑", "open_topics": ["是否会消失", "寿命"]})
    assert "跨会话工作记忆" in out
    assert "在聊木星大红斑" in out
    assert "是否会消失" in out and "寿命" in out


def test_format_caps_topics_at_six():
    """最多注入 6 个待跟进话题——它是每轮无条件注入的，不能无限长。"""
    out = M.format_working_memory({"summary": "x", "open_topics": [f"待办{i}" for i in range(12)]})
    assert "待办5" in out
    assert "待办6" not in out, "超过 6 个没被截断"


def test_format_works_with_only_topics():
    out = M.format_working_memory({"summary": "", "open_topics": ["只有话题"]})
    assert "只有话题" in out


# ── 兜底更新（LLM 不可用时） ────────────────────────────────────────────────

def test_rule_update_adds_topic_and_caps():
    from starforge.multiagent import _rule_working_memory
    prev = {"summary": "旧摘要", "open_topics": [f"旧话题{i}" for i in range(6)]}
    out = _rule_working_memory(prev, "木星大红斑会消失吗", "会，约70年后", "木星大红斑")
    assert out["open_topics"][-1] == "木星大红斑"      # 新话题进队尾
    assert len(out["open_topics"]) <= 6                # FIFO 上限
    assert "木星大红斑会消失吗" in out["summary"]      # 只由本轮文本拼装


def test_rule_update_drops_addressed_topics():
    """本轮回答里已经出现的话题视为已解决，移出待跟进列表。"""
    from starforge.multiagent import _rule_working_memory
    prev = {"summary": "", "open_topics": ["木星大红斑", "黑洞视界"]}
    out = _rule_working_memory(prev, "黑洞是什么", "黑洞视界是时空边界", "黑洞")
    assert "黑洞视界" not in out["open_topics"]


# ── 注入点：只能进 memory_text，不能污染命中判定 ─────────────────────────────

def test_load_memory_node_injects_working_memory(tmp_db, monkeypatch):
    """跨会话场景的端到端断言。

    会话 A 聊过木星大红斑，会话 B 问"那它会消失吗"——原句里没有"木星"，
    语义检索必然命不中（这里用空的 search_research 模拟）。工作记忆必须
    仍然把它带进上下文，否则这个洞就没补上。
    """
    from starforge import multiagent as MA
    M.save_working_memory("用户在研究木星大红斑", ["大红斑是否会消失"], user_id="u1")

    monkeypatch.setattr(MA, "search_research", lambda *a, **k: [])
    monkeypatch.setattr(MA, "qa_get", lambda *a, **k: None)
    monkeypatch.setattr(MA, "qa_set", lambda *a, **k: None)
    monkeypatch.setattr(MA, "semantic_get", lambda *a, **k: None)

    out = MA.load_memory_node(MA.AgentState(request="那它会消失吗", user_id="u1"))
    assert "跨会话工作记忆" in out["memory_text"]
    assert "大红斑是否会消失" in out["memory_text"]


def test_working_memory_not_injected_after_first_turn(tmp_db, monkeypatch):
    """**只在会话第一轮注入**（2026-09-12 收紧）。

    第二轮起 thread checkpoint 里已经有 `summary + conversation`，`_history_text`
    会把同一批内容注入专家提示词 —— 再叠一份工作记忆是重复，而且它是无条件注入，
    每轮都注等于每轮多开一个污染面。

    判据是 `not state.conversation`：conversation 跨轮累积、不在 begin_turn 里清，
    所以"空"就等于"本会话第一次跑"。
    """
    from starforge import multiagent as MA
    M.save_working_memory("用户在研究木星大红斑", ["大红斑是否会消失"], user_id="u1")

    monkeypatch.setattr(MA, "search_research", lambda *a, **k: [])
    monkeypatch.setattr(MA, "qa_get", lambda *a, **k: None)
    monkeypatch.setattr(MA, "qa_set", lambda *a, **k: None)
    monkeypatch.setattr(MA, "semantic_get", lambda *a, **k: None)

    # 首轮：conversation 为空 → 注入
    first = MA.load_memory_node(MA.AgentState(request="那它会消失吗", user_id="u1"))
    assert "跨会话工作记忆" in first["memory_text"]

    # 第二轮：conversation 已有内容 → 不注入
    later = MA.load_memory_node(MA.AgentState(
        request="那它会消失吗", user_id="u1",
        conversation=["用户：那它会消失吗", "助手：会慢慢缩小。"],
    ))
    assert "跨会话工作记忆" not in later["memory_text"], \
        "非首轮仍注入了工作记忆（与 _history_text 重复，且每轮多一个污染面）"


def test_working_memory_does_not_pollute_hit_judgement(tmp_db, monkeypatch):
    """三条硬约束的回归：注入工作记忆不能改变 memory_hits / memory_high。

    理由：old_memory/old_topic/memory_hits/high_score 都由 Milvus 命中派生，
    工作记忆混进去会把 memory_high 抬成 True，让专家走"无搜索 agent"——
    等于用一句摘要骗系统说"记忆已覆盖"，从此不再联网。
    """
    from starforge import multiagent as MA
    M.save_working_memory("很长的摘要" * 20, ["话题"], user_id="u1")

    monkeypatch.setattr(MA, "search_research", lambda *a, **k: [])
    monkeypatch.setattr(MA, "qa_get", lambda *a, **k: None)
    monkeypatch.setattr(MA, "qa_set", lambda *a, **k: None)
    monkeypatch.setattr(MA, "semantic_get", lambda *a, **k: None)

    out = MA.load_memory_node(MA.AgentState(request="随便问点什么", user_id="u1"))
    assert out["memory_hits"] == 0, "工作记忆被算成了长期记忆命中"
    assert out["memory_high"] is False, "工作记忆把 memory_high 抬起来了"
    assert out["old_memory"] == "" and out["old_topic"] == ""


def test_working_memory_can_be_disabled(tmp_db, monkeypatch):
    """测评必须能关掉工作记忆的注入 —— 否则结果不可复现。

    实测踩到：EvalRun 期间工作记忆里残留着上一轮的木星大红斑内容，
    而那道题问的是黑洞星，模型收到一段无关的"之前聊到…"后没去联网，轨迹断言失败。
    `--clean-redis` 清不到它（工作记忆在 SQLite）。
    """
    from starforge import multiagent as MA
    M.save_working_memory("上次聊了木星大红斑", ["大红斑"], user_id="u1")
    monkeypatch.setattr(MA, "search_research", lambda *a, **k: [])
    monkeypatch.setattr(MA, "qa_get", lambda *a, **k: None)
    monkeypatch.setattr(MA, "qa_set", lambda *a, **k: None)
    monkeypatch.setattr(MA, "semantic_get", lambda *a, **k: None)

    MA.set_working_memory(False)
    try:
        out = MA.load_memory_node(MA.AgentState(request="黑洞星是什么", user_id="u1"))
        assert "跨会话工作记忆" not in out["memory_text"], "关掉后仍在注入"
        assert "木星大红斑" not in out["memory_text"]
    finally:
        MA.set_working_memory(True)

    # 打开时应当注入（确认开关真的在起作用，而不是碰巧没内容）
    out2 = MA.load_memory_node(MA.AgentState(request="黑洞星是什么", user_id="u1"))
    assert "木星大红斑" in out2["memory_text"], "打开时没注入"


def test_working_memory_off_by_default_when_persist_off(tmp_db, monkeypatch):
    """两个开关都关时（测评状态），连读都不读。"""
    from starforge import multiagent as MA
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", False)
    called = {"n": 0}
    monkeypatch.setattr(MA, "load_working_memory",
                        lambda uid: called.update(n=called["n"] + 1) or {"summary": "x", "open_topics": []})
    MA._working_memory_worker({"answer": "答案", "user_id": "u1"})
    assert called["n"] == 0, "关闭状态下不该读工作记忆"


def test_rule_update_only_echoes_inputs():
    """兜底更新只由【已有工作记忆 + 本轮文本】拼装，不引入任何外部知识。

    这是它相对 LLM 版的核心优势：即使模型挂了，也不会凭空写出用户没说过的偏好。
    它输出的每个片段都必须能在输入里找到。
    """
    from starforge.multiagent import _rule_working_memory
    prev = {"summary": "在聊行星", "open_topics": ["土星环"]}
    out = _rule_working_memory(prev, "木星大红斑会消失吗", "约70年后", "木星大红斑")
    assert "在聊行星" in out["summary"]                    # 沿用旧摘要
    assert "木星大红斑会消失吗" in out["summary"]          # 只追加本轮问句
    assert set(out["open_topics"]) <= {"土星环", "木星大红斑"}
    # 不该出现输入里没有的词
    assert "黑洞" not in out["summary"] and "黑洞" not in "".join(out["open_topics"])
