"""记忆隔离开关 `_MEMORY_PERSIST` / `set_memory_persistence` 的测试。

这是"测评答案不沉淀进长期记忆库"（A 方案）的关键：关闭时 _memory_creator_worker /
_memory_updater_worker / profile_updater_node 必须直接跳过，不 invoke 任何 agent。
若改坏（比如忘了开关判断），测评又会把答案写进 Milvus → 下次命中记忆→不联网→失真。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import starforge.multiagent as ma


def test_default_is_on():
    assert ma._MEMORY_PERSIST is True


def test_switch_toggle():
    ma.set_memory_persistence(False)
    assert ma._MEMORY_PERSIST is False
    ma.set_memory_persistence(True)
    assert ma._MEMORY_PERSIST is True
    ma._MEMORY_PERSIST = True  # 恢复，避免污染其它测试


def test_creator_worker_skips_invoke_when_off(monkeypatch):
    """开关关闭时，_memory_creator_worker 不应调用 memory_creator_agent.invoke。"""
    calls = {"n": 0}

    class _Noop:
        def invoke(self, *a, **k):
            calls["n"] += 1
            return None

    monkeypatch.setattr(ma, "memory_creator_agent", _Noop())
    ma._MEMORY_PERSIST = False
    try:
        ma._memory_creator_worker({"answer": "火星有水冰。"})
        assert calls["n"] == 0, "关闭状态不应 invoke 记忆 agent"
    finally:
        ma._MEMORY_PERSIST = True


def test_creator_worker_invokes_when_on(monkeypatch):
    calls = {"n": 0}

    class _Noop:
        def invoke(self, *a, **k):
            calls["n"] += 1
            return None

    monkeypatch.setattr(ma, "memory_creator_agent", _Noop())
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({"answer": "火星有水冰。"})
    assert calls["n"] == 1, "开启状态应正常 invoke 记忆 agent"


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
