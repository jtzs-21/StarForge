"""语义缓存的测评隔离开关（离线，用假 Redis，不联网）。"""

import pytest
import starforge.core.cache as C

class _FakeRedis:
    """最小可用的假 Redis：只用到 get/mget/set/scan_iter。"""

    def __init__(self):
        self.store: dict[str, str] = {}
        self.last_count = None
        self.gets: list[str] = []
        self.mgets: list[list[str]] = []

    def get(self, k):
        self.gets.append(k)
        return self.store.get(k)

    def mget(self, keys):
        keys = list(keys)
        self.mgets.append(keys)
        return [self.store.get(k) for k in keys]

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
    """关掉再打开必须恢复 —— 测评结束要还原成生产行为。"""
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
    """两处缓存查询的 `scan_iter` **必须显式带 count**。"""
    fake_redis.store["semantic:x"] = '{"emb": [1.0, 0.0], "result": "命中内容"}'
    C.semantic_get("你好")
    assert fake_redis.last_count is not None, "semantic_get 的 scan 没带 count"

    fake_redis.last_count = None
    C.qa_get("u1", "你好")
    assert fake_redis.last_count is not None, "qa_get 的 scan 没带 count"


# ── L3 读取：一次 MGET，不是 N 次 GET ────────────────────────────────────
# 这段跑在首字之前（记忆加载与安全门并行）。原来是 scan 循环里逐条 `r.get(key)`，
# 每条还带 1024 维向量 + 正文（几十 KB）—— 缓存一多，每个问题都要多付 N 次往返。

def test_semantic_read_uses_one_mget(fake_redis):
    for i in range(5):
        C.semantic_set(f"问题{i}", f"正文{i}", ttl=3600)
    fake_redis.gets.clear()
    fake_redis.mgets.clear()

    assert C.semantic_get("问题0") == "正文0"
    assert len(fake_redis.mgets) == 1, f"读了 {len(fake_redis.mgets)} 次 mget"
    assert len(fake_redis.gets) == 0, f"仍在逐条 get：{fake_redis.gets}"


def test_semantic_read_skips_missing_or_broken_entries(fake_redis):
    """过期/坏 JSON 的条目跳过而不是整批失败。"""
    C.semantic_set("好条目", "正文", ttl=3600)
    fake_redis.store[f"{C.SEMANTIC_PREFIX}坏"] = "{不是 json"
    fake_redis.store[f"{C.SEMANTIC_PREFIX}空"] = ""

    assert C.semantic_get("好条目") == "正文", "一条坏数据把整批读取拖挂了"


def test_semantic_read_is_quiet_when_cache_is_empty(fake_redis):
    best, stats = C.semantic_get_stats("随便问")
    assert best is None and stats["candidates"] == 0


# ── 淘汰策略自检：noeviction + 设了 maxmemory = 写缓存会静默全失败 ──────────

def _policy_redis(monkeypatch, policy, maxmem):
    class FakeRedis:
        @staticmethod
        def config_get(name):
            if name == "maxmemory-policy":
                return {"maxmemory-policy": policy}
            if name == "maxmemory":
                return {"maxmemory": maxmem}
            return {}

    monkeypatch.setattr(C, "_get_redis", lambda: FakeRedis())


def test_eviction_selfcheck_warns_on_noeviction(monkeypatch, caplog):
    _policy_redis(monkeypatch, "noeviction", 256 * 1024 * 1024)
    with caplog.at_level("WARNING"):
        C.warn_if_eviction_unsafe()
    assert any("volatile-lru" in r.message for r in caplog.records), \
        f"noeviction 且设了上限却没告警: {[r.message for r in caplog.records]}"


def test_eviction_selfcheck_is_quiet_without_a_limit(monkeypatch, caplog):
    """maxmemory=0（不设上限）时 noeviction 永远不会触发，别制造噪音。"""
    _policy_redis(monkeypatch, "noeviction", 0)
    with caplog.at_level("WARNING"):
        C.warn_if_eviction_unsafe()
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_eviction_selfcheck_survives_a_locked_down_redis(monkeypatch):
    """托管实例常禁 CONFIG —— 读不到就跳过，不许抛出。"""
    class Denied:
        @staticmethod
        def config_get(_name):
            raise RuntimeError("NOPERM this user has no permissions")

    monkeypatch.setattr(C, "_get_redis", lambda: Denied())
    C.warn_if_eviction_unsafe()      # 不抛就算过


# ── 缓存与检查点同实例：这也是不能直接设 volatile-lru 的原因 ────────────────
# maxmemory-policy 是**实例级**的；默认部署里同一个 Redis 还存着 LangGraph 的会话
# 检查点（同样带 TTL）。volatile-lru 按最近使用淘汰 → 缓存每分钟都在写（很新），
# 三天没聊的会话很旧，内存一紧先掉的是会话。所以先隔离、再设。

def test_eviction_warning_tells_you_to_isolate_first(monkeypatch, caplog):
    _policy_redis(monkeypatch, "noeviction", 256 * 1024 * 1024)
    monkeypatch.setattr(C.settings, "cache_redis_url", "")
    with caplog.at_level("WARNING"):
        C.warn_if_eviction_unsafe()
    msg = " ".join(r.message for r in caplog.records)
    assert "CACHE_REDIS_URL" in msg, f"没提示先隔离实例: {msg}"
    assert "会话" in msg, f"没说明会话检查点也在 volatile 集合里: {msg}"


def test_eviction_warning_is_direct_once_the_cache_is_isolated(monkeypatch, caplog):
    _policy_redis(monkeypatch, "noeviction", 256 * 1024 * 1024)
    monkeypatch.setattr(C.settings, "cache_redis_url", "redis://cache:6379/0")
    with caplog.at_level("WARNING"):
        C.warn_if_eviction_unsafe()
    msg = " ".join(r.message for r in caplog.records)
    assert "volatile-lru" in msg and "CACHE_REDIS_URL" not in msg, msg


def test_cache_uses_its_own_redis_url_when_configured(monkeypatch):
    """CACHE_REDIS_URL 一旦配了，缓存就连它，不再蹭主实例。"""
    seen: list = []

    def _from_url(url, **_kw):
        seen.append(url)
        return type("R", (), {"ping": lambda self: True})()

    monkeypatch.setattr(C.redis.Redis, "from_url", staticmethod(_from_url))
    monkeypatch.setattr(C, "_r", None)
    monkeypatch.setattr(C.settings, "cache_redis_url", "redis://cache:6379/0")
    C._get_redis()
    assert seen == ["redis://cache:6379/0"], seen


def test_cache_falls_back_to_the_main_redis(monkeypatch):
    seen: list = []

    def _from_url(url, **_kw):
        seen.append(url)
        return type("R", (), {"ping": lambda self: True})()

    monkeypatch.setattr(C.redis.Redis, "from_url", staticmethod(_from_url))
    monkeypatch.setattr(C, "_r", None)
    monkeypatch.setattr(C.settings, "cache_redis_url", "")
    C._get_redis()
    assert seen == [C.settings.redis_url], seen
