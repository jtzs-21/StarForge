"""记忆隔离开关 `_MEMORY_PERSIST` / `set_memory_persistence` 的测试。

这是"测评答案不沉淀进长期记忆库"（A 方案）的关键：关闭时 _memory_creator_worker /
_memory_updater_worker / profile_updater_node 必须直接跳过，不写任何东西。
若改坏（比如忘了开关判断），测评又会把答案写进 Milvus → 下次命中记忆→不联网→失真。

**接缝换过三次**，接缝本身不是被测对象，测的意图始终是"关闭不写 / 开启要写"：
1. 最早的 `memory_creator_agent`（一个 LLM agent）；
2. 2026-09-11 换成 `extract_memories` + `save_research(infer=False)`（自建提炼）；
3. 2026-09-12 换成 `save_research`（提炼回到 mem0 的 `add(infer=True)` 内部）。
   **`extract_memories` 已随 `extraction.py` 一起删除** —— 从那以后没人能
   在写入前"拿到条目再决定写不写"，所以更新路径的安全属性移到了
   `memory.replace_topic`（见文件末尾两条）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import starforge.multiagent as ma  # noqa: E402
import starforge.memory as M  # noqa: E402


class _Client:
    def has_collection(self, _name):
        return True


def _stub(monkeypatch, calls):
    """替掉写入，让测试离线且能数调用次数。返回 1 表示"写进了一条"。"""
    monkeypatch.setattr(ma, "save_research",
                        lambda *a, **k: (calls.update(n=calls["n"] + 1), 1)[1])


def test_default_is_on():
    assert ma._MEMORY_PERSIST is True


def test_switch_toggle():
    ma.set_memory_persistence(False)
    assert ma._MEMORY_PERSIST is False
    ma.set_memory_persistence(True)
    assert ma._MEMORY_PERSIST is True
    ma._MEMORY_PERSIST = True  # 恢复，避免污染其它测试


def test_creator_worker_skips_write_when_off(monkeypatch):
    """开关关闭时，_memory_creator_worker 不应写记忆库。"""
    calls = {"n": 0}
    _stub(monkeypatch, calls)
    ma._MEMORY_PERSIST = False
    try:
        ma._memory_creator_worker({"answer": "火星有水冰。"})
        assert calls["n"] == 0, "关闭状态不应写入记忆库"
    finally:
        ma._MEMORY_PERSIST = True


def test_creator_worker_writes_when_on(monkeypatch):
    calls = {"n": 0}
    _stub(monkeypatch, calls)
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({"answer": "火星有水冰。", "topic": "火星水冰", "user_id": "u1"})
    assert calls["n"] == 1, "开启状态应正常写入记忆库"


def test_creator_worker_treats_zero_written_as_normal(monkeypatch):
    """写入返回 0 条 = mem0 判定这段内容不值得长期记住 —— 是正常结果，不是失败。

    换 mem0 之前，这个判断发生在 worker 里（"提炼为空就 return，连 save_research
    都不调"）。现在提炼在 mem0 内部，worker 拿不到"写之前"的条目，只能看返回值。
    所以这里锁的是：**返回 0 时链路平静收尾** —— 不抛异常、不重试、不删任何东西。
    """
    calls = {"n": 0}
    monkeypatch.setattr(ma, "save_research", lambda *a, **k: (calls.update(n=calls["n"] + 1), 0)[1])
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({"answer": "今晚 21:40 木星过中天。", "topic": "观星", "user_id": "u1"})
    assert calls["n"] == 1, "应当只尝试写入一次（不重试）"


def test_creator_worker_forwards_harvested_sources(monkeypatch):
    """写入时必须带上从「## 📚 来源」抓到的 URL。

    原先 142 条记忆里 130 条 sources 为空 —— 回答里明明有来源小节。
    """
    seen = {}
    monkeypatch.setattr(ma, "save_research",
                        lambda topic, content, **kw: seen.update(kw, topic=topic, content=content) or 1)
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({
        "answer": "## 🔍 主要发现\n银河呈淡雾状乳白色带\n## 📚 来源\n- NASA - https://science.nasa.gov/x\n",
        "topic": "银河", "user_id": "u1",
    })
    assert seen.get("sources") == ["https://science.nasa.gov/x"], f"来源没带上: {seen}"
    # 整段回答交给 mem0 提炼，**不自行切分**（切分会让它在半个语境上提炼）
    assert "银河呈淡雾状乳白色带" in seen.get("content", ""), "没有把整段回答传下去"


def test_updater_keeps_old_memory_when_nothing_written(monkeypatch):
    """一条新内容都没写进去时**不得删除旧记忆** —— 先删后写会把数据白丢。

    这个安全属性现在住在 `memory.replace_topic` 里（见它的 docstring）：
    先记下旧 id → 写新的 → 确实写进去了才按 id 删旧的。
    """
    deleted = {"n": 0}
    monkeypatch.setattr(M, "list_by_topic",
                        lambda t, limit=100: {"memories": [{"id": "old1"}, {"id": "old2"}]})
    monkeypatch.setattr(M, "save_research", lambda *a, **k: 0)      # 一条都没写进去
    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    monkeypatch.setattr(M.store, "delete_by_ids",
                        lambda *a, **k: (deleted.update(n=deleted["n"] + 1), 0)[1])

    assert M.replace_topic("木星大红斑", "闲聊一句") == 0
    assert deleted["n"] == 0, "没写进新内容却删了旧记忆"


def test_updater_clears_old_only_after_new_is_written(monkeypatch):
    """写进去了才清旧的，且**按 id 清**（不是按主题表达式）。

    按主题表达式删会连刚写进去的一起删掉 —— 这是换 mem0 时最容易踩的坑，
    因为 `replace_topic` 里"写"与"删"紧挨着。
    """
    seen = {}
    monkeypatch.setattr(M, "list_by_topic",
                        lambda t, limit=100: {"memories": [{"id": "old1"}, {"id": "old2"}]})
    monkeypatch.setattr(M, "save_research", lambda *a, **k: 2)
    monkeypatch.setattr(M.store, "get_client", lambda: _Client())
    monkeypatch.setattr(M.store, "delete_by_ids",
                        lambda _c, _n, ids: (seen.update(ids=list(ids)), 2)[1])

    assert M.replace_topic("木星大红斑", "新的回答") == 2
    assert seen.get("ids") == ["old1", "old2"], "应当只按旧 id 删，不能按主题表达式删"


def test_profile_updater_skips_when_off(monkeypatch):
    """关闭时 profile_updater_node 不写画像（save_profile 不被调用）。"""
    calls = {"n": 0}

    def fake_save(key, value):
        calls["n"] += 1

    monkeypatch.setattr(ma, "save_profile", fake_save)
    ma._MEMORY_PERSIST = False
    try:
        ma.profile_updater_node({"profiles": [{"key": "家乡", "value": "武汉"}]})
        assert calls["n"] == 0, "关闭状态不写画像"
    finally:
        ma._MEMORY_PERSIST = True
