"""记忆隔离开关 `_MEMORY_PERSIST` / `set_memory_persistence` 的测试。

这是"测评答案不沉淀进长期记忆库"（A 方案）的关键：关闭时 _memory_creator_worker /
_memory_updater_worker / profile_updater_node 必须直接跳过，不写任何东西。
若改坏（比如忘了开关判断），测评又会把答案写进 Milvus → 下次命中记忆→不联网→失真。

接缝说明：原先这两个测试 monkeypatch `memory_creator_agent`（一个 LLM agent）。
该 agent 已删除——记忆沉淀改为 extraction 一次提炼 + save_research(infer=False)
直接落库。接缝换成 save_research，**测的意图完全没变**（关闭不写 / 开启要写）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import starforge.multiagent as ma


def _stub(monkeypatch, calls):
    """替掉提炼与写入，让测试离线且能数调用次数。"""
    monkeypatch.setattr(ma, "extract_memories",
                        lambda *a, **k: [{"text": "火星有水冰", "kind": "knowledge", "quote": "火星有水冰"}])
    monkeypatch.setattr(ma, "save_research",
                        lambda *a, **k: calls.update(n=calls["n"] + 1))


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


def test_creator_worker_skips_write_when_nothing_extracted(monkeypatch):
    """提炼为空 = 这段内容不值得长期记住 —— 不写，且这不是失败。"""
    calls = {"n": 0}
    monkeypatch.setattr(ma, "extract_memories", lambda *a, **k: [])
    monkeypatch.setattr(ma, "save_research", lambda *a, **k: calls.update(n=calls["n"] + 1))
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({"answer": "今晚 21:40 木星过中天。", "topic": "观星", "user_id": "u1"})
    assert calls["n"] == 0


def test_creator_worker_forwards_harvested_sources(monkeypatch):
    """写入时必须带上从「## 📚 来源」抓到的 URL。

    原先 142 条记忆里 130 条 sources 为空 —— 回答里明明有来源小节。
    """
    seen = {}
    monkeypatch.setattr(ma, "extract_memories",
                        lambda *a, **k: [{"text": "银河呈淡雾状乳白色带", "kind": "knowledge",
                                          "quote": "银河呈淡雾状乳白色带"}])
    monkeypatch.setattr(ma, "save_research", lambda topic, texts, **kw: seen.update(kw, texts=texts))
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({
        "answer": "## 🔍 主要发现\n银河呈淡雾状乳白色带\n## 📚 来源\n- NASA - https://science.nasa.gov/x\n",
        "topic": "银河", "user_id": "u1",
    })
    assert seen.get("sources") == ["https://science.nasa.gov/x"], f"来源没带上: {seen}"


def test_updater_keeps_old_memory_when_nothing_extracted(monkeypatch):
    """提炼为空时**不得删除旧记忆** —— 先删后写会把数据白丢。"""
    deleted = {"n": 0}
    monkeypatch.setattr(ma, "extract_memories", lambda *a, **k: [])
    monkeypatch.setattr(ma, "delete_research", lambda t: deleted.update(n=deleted["n"] + 1))
    ma._MEMORY_PERSIST = True
    ma._memory_updater_worker({"answer": "闲聊一句", "old_topic": "木星大红斑", "user_id": "u1"})
    assert deleted["n"] == 0, "提炼为空却删了旧记忆"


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
