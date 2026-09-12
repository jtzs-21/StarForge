"""语义缓存的测评隔离开关（离线，用假 Redis，不联网）。

这是本项目**第二次**踩到"跨题污染导致测评不可复现"——第一次是工作记忆
（存在 SQLite，`--clean-redis` 清不到），这次是 L1/L3 语义缓存。

所以这里不只测"开关能关"，还要测**读写两侧都关**：只关读不关写，
缓存仍会被本题填进去（只是本题读不到），下一轮换题序就复现不了。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402
import starforge.cache as C  # noqa: E402


class _FakeRedis:
    """最小可用的假 Redis：只用到 get/set/scan_iter。"""

    def __init__(self):
        self.store: dict[str, str] = {}

    def get(self, k):
        return self.store.get(k)

    def set(self, k, v, ex=None):
        self.store[k] = v

    def scan_iter(self, pattern):
        prefix = pattern.rstrip("*")
        return [k for k in list(self.store) if k.startswith(prefix)]

    def delete(self, k):
        self.store.pop(k, None)


@pytest.fixture
def fake_redis(monkeypatch):
    r = _FakeRedis()
    monkeypatch.setattr(C, "_get_redis", lambda: r)
    monkeypatch.setattr(C, "_embed", lambda q: [1.0, 0.0, 0.0])  # 同向量 → 余弦 1.0，必过阈值
    C.set_semantic_cache(True)
    yield r
    C.set_semantic_cache(True)


def test_semantic_writes_and_reads_when_enabled(fake_redis):
    C.semantic_set("木星大红斑", "搜索结果正文", ttl=3600)
    assert C.semantic_get("木星大红斑") == "搜索结果正文"


def test_semantic_read_is_off_when_disabled(fake_redis):
    C.semantic_set("木星大红斑", "搜索结果正文", ttl=3600)
    C.set_semantic_cache(False)
    assert C.semantic_get("木星大红斑") is None, "关掉后仍读到了缓存"


def test_semantic_write_is_off_when_disabled(fake_redis):
    """只关读不关写是不够的 —— 缓存仍会被填进去，换题序就复现不了。"""
    C.set_semantic_cache(False)
    C.semantic_set("木星大红斑", "搜索结果正文", ttl=3600)
    assert fake_redis.store == {}, f"关掉后仍写入了缓存: {fake_redis.store}"


def test_qa_writes_and_reads_when_enabled(fake_redis):
    C.qa_set("u1", "木星大红斑会消失吗", "记忆片段", "旧记忆", "木星大红斑", ["木星大红斑"])
    got = C.qa_get("u1", "木星大红斑会消失吗")
    assert got and got["memory_text"] == "记忆片段"


def test_qa_read_is_off_when_disabled(fake_redis):
    C.qa_set("u1", "木星大红斑会消失吗", "记忆片段")
    C.set_semantic_cache(False)
    assert C.qa_get("u1", "木星大红斑会消失吗") is None, "关掉后仍读到了 L1 缓存"


def test_qa_write_is_off_when_disabled(fake_redis):
    C.set_semantic_cache(False)
    C.qa_set("u1", "木星大红斑会消失吗", "记忆片段")
    assert fake_redis.store == {}, f"关掉后仍写入了 L1 缓存: {fake_redis.store}"


def test_switch_is_reversible(fake_redis):
    """关掉再打开必须恢复 —— 测评结束要还原成生产行为。

    断言的是开关可逆，而不是"读一遍源码看默认值是 True"：
    后者用 reload 实现会重置模块级单例（Redis 连接、embedding 客户端），
    在测试间留下副作用。
    """
    C.semantic_set("木星大红斑", "搜索结果正文", ttl=3600)
    C.set_semantic_cache(False)
    assert C.semantic_get("木星大红斑") is None
    C.set_semantic_cache(True)
    assert C.semantic_get("木星大红斑") == "搜索结果正文", "重新打开后没恢复"

    C.set_semantic_cache(False)
    C.set_semantic_cache(True)
    C.qa_set("u1", "问题", "片段")
    assert C.qa_get("u1", "问题") is not None, "L1 没恢复"
