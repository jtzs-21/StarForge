"""语义缓存的测评隔离开关（离线，用假 Redis，不联网）。

跨题污染会让测评不可复现 —— 污染源是 L1/L3 语义缓存。

所以这里不只测"开关能关"，还要测**读写两侧都关**：只关读不关写，
缓存仍会被本题填进去（只是本题读不到），下一轮换题序就复现不了。
"""

import pytest
import starforge.core.cache as C

class _FakeRedis:
    """最小可用的假 Redis：只用到 get/set/scan_iter。

    `scan_iter` **必须收下 `count`** —— 真 redis-py 的签名就是
    `scan_iter(match=None, count=None, _type=None)`，假对象少接一个参数就会把
    "调用方忘了传 count"这件事变成一个 TypeError，而不是一条说明问题的断言。
    `last_count` 让测试能观察到调用方到底传了什么。
    """

    def __init__(self):
        self.store: dict[str, str] = {}
        self.last_count = None

    def get(self, k):
        return self.store.get(k)

    def set(self, k, v, ex=None):
        self.store[k] = v

    def scan_iter(self, pattern, count=None):
        self.last_count = count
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

    断言的是开关可逆，而不是"读一遍源码看默认值是 True"：后者用 reload 实现会重置
    模块级单例（Redis 连接、embedding 客户端），在测试间留下副作用。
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


def test_cache_scans_pass_an_explicit_count(fake_redis):
    """两处缓存查询的 `scan_iter` **必须显式带 count**。

    不给的话 redis-py 用服务端默认值 10。这不只是"慢一点"：`SCAN` 遍历的是
    **整个键空间**，`MATCH` 只过滤返回哪些、不减少遍历量 —— 而这个 Redis 库里
    绝大多数键是 LangGraph 的检查点。实测同一台机器：

        DBSIZE=30698   scan_iter 默认 1.233s   count=500 0.035s
        DBSIZE=5555    scan_iter 默认 0.233s   count=500 0.007s

    也就是说成本正比于**全库键数**，而这两次查询在 `load_memory_node` 里**每轮都跑**
    —— 等于每问一句就自己把下一句的记忆查询拖慢一点。删掉会话检查点只能把常数降
    5 倍，切断这条增长曲线的就是 count。
    """
    fake_redis.store["semantic:x"] = '{"emb": [1.0, 0.0], "result": "命中内容"}'
    C.semantic_get("你好")
    assert fake_redis.last_count is not None, "semantic_get 的 scan 没带 count"

    fake_redis.last_count = None
    C.qa_get("u1", "你好")
    assert fake_redis.last_count is not None, "qa_get 的 scan 没带 count"
