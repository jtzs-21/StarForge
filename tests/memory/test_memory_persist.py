"""记忆隔离开关 `_MEMORY_PERSIST` / `set_memory_persistence` 的测试。

这是"测评答案不沉淀进长期记忆库"的关键：关闭时 _memory_creator_worker /
_memory_updater_worker / profile_updater_node 必须直接跳过，不写任何东西。若改坏
（比如忘了开关判断），测评又会把答案写进 Milvus → 下次命中记忆 → 不联网 → 失真。

> ⚠️ **桩必须打在真正的调用点上，并且要断言"被调用了几次"** —— 桩一旦没打中，测试
> 就不再是"测试通过"，而是**真的跑 LLM agent 往生产集合写入**，下面两个 agent
> **必须**被打桩就是为这个。
"""

import starforge.orchestration.multiagent as ma
import starforge.sources.memory as M

class _FakeAgent:
    """假记忆 agent：记下被调用几次、收到什么提示词。**不跑 LLM、不写库。**"""

    def __init__(self):
        self.calls: list[str] = []

    def invoke(self, payload):
        self.calls.append(payload["messages"][0]["content"])
        return {}

def _stub_agents(monkeypatch):
    """把两个记忆 agent 换成假的。返回 (creator, updater)。"""
    creator, updater = _FakeAgent(), _FakeAgent()
    monkeypatch.setattr(ma, "memory_creator_agent", creator)
    monkeypatch.setattr(ma, "memory_updater_agent", updater)
    # 来源写入与缓存失效是副作用，测试里拦掉
    monkeypatch.setattr(ma, "save_topic_sources", lambda *a, **k: None)
    monkeypatch.setattr(ma, "harvest_sources", lambda _a: [])
    return creator, updater

def test_default_is_on():
    assert ma._MEMORY_PERSIST is True

def test_creator_worker_skips_agent_when_off(monkeypatch):
    """开关关闭时连 agent 都不该起 —— 它一起就会调 memory_save 写库。"""
    creator, _ = _stub_agents(monkeypatch)
    ma._MEMORY_PERSIST = False
    try:
        ma._memory_creator_worker({"answer": "火星有水冰。"})
        assert creator.calls == [], "关闭状态仍然起了记忆 agent"
    finally:
        ma._MEMORY_PERSIST = True

def test_creator_worker_runs_agent_when_on(monkeypatch):
    creator, _ = _stub_agents(monkeypatch)
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({"answer": "火星有水冰。", "topic": "火星水冰", "user_id": "u1"})
    assert len(creator.calls) == 1, "开启状态没起记忆 agent"
    # topic 由**我们**定，不让 agent 现编 —— 见 _memory_creator_worker 的说明
    assert "火星水冰" in creator.calls[0], f"没把主题传给 agent: {creator.calls[0][:80]}"
    assert "火星有水冰" in creator.calls[0], "没把回答传给 agent"

def test_creator_worker_forwards_harvested_sources(monkeypatch):
    """来源必须写到主题级（阶段 7），不能因为回到 agent 就丢了。"""
    creator, _ = _stub_agents(monkeypatch)
    seen = {}
    monkeypatch.setattr(ma, "harvest_sources", lambda a: ["https://science.nasa.gov/x"])
    monkeypatch.setattr(ma, "save_topic_sources",
                        lambda topic, srcs, **k: seen.update(topic=topic, srcs=srcs))
    ma._MEMORY_PERSIST = True
    ma._memory_creator_worker({"answer": "## 🔍 主要发现\n银河呈淡雾状\n## 📚 来源\n- NASA - https://x\n",
                               "topic": "银河", "user_id": "u1"})
    assert seen.get("srcs") == ["https://science.nasa.gov/x"], f"来源没带上: {seen}"
    assert seen.get("topic") == "银河"

def test_updater_never_deletes_old_memories(monkeypatch):
    """更新记忆**不删任何东西** —— 交给 mem0 自己去重，别加回先删后写。

    `memory_save` 工具本体只有 `save_research(topic, content)`，updater agent 说"覆盖
    存入"，机制上只是再用同一个 topic 落一次。"更新"由 mem0 自己的两层实现（Phase 1
    取已有记忆喂给提炼 LLM + 写入前 md5 去重）；`delete_research` 不在更新路径上。
    """
    _, updater = _stub_agents(monkeypatch)
    calls = {"deleted": 0}
    # 两条删除路径全盯住：领域函数 + store 的删除原语
    monkeypatch.setattr(M, "delete_research",
                        lambda t: (calls.update(deleted=calls["deleted"] + 1), 0)[1])
    monkeypatch.setattr(M.store, "delete_by_expr",
                        lambda *a, **k: (calls.update(deleted=calls["deleted"] + 1), 0)[1])

    ma._MEMORY_PERSIST = True
    ma._memory_updater_worker({"answer": "新内容", "old_memory": "旧内容",
                               "old_topic": "木星大红斑", "user_id": "u1"})

    assert len(updater.calls) == 1, "更新路径没起记忆 agent"
    assert calls["deleted"] == 0, "更新路径删了旧记忆 —— mem0 时代不删，靠它自己去重"
    # 更新要把旧记忆带给 agent 做合并（这是 update 与 new 的唯一区别）
    assert "旧内容" in updater.calls[0], "没把旧记忆传给 agent"

def test_memory_save_reports_zero_without_raising(monkeypatch):
    """`save_research` 返回 0 条是**正常结果**，不是失败。

    "0 条"的判断与日志在 `memory_save` 工具里（只有它拿得到返回值，上层隔着一次
    agent 调用看不到）。这里锁住它不抛异常 —— 工具抛异常会让整个 agent 轨迹失败。
    """
    import starforge.tools.memory_tools as T

    monkeypatch.setattr(T, "save_research", lambda *a, **k: 0)
    out = T.memory_save.invoke({"content": "今晚 21:40 木星过中天。", "topic": "观星"})
    assert "观星" in str(out), f"返回值不对: {out}"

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


# ============================================================
# 用户画像删除（记忆库弹层手动删）
# ============================================================

def _to_temp_profile_db(monkeypatch, tmp_path):
    """把画像表指到临时库 —— 测试绝不写用户的 data/starforge_memory.db。"""
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "mem.db")


def test_delete_profile_removes_exactly_that_key(monkeypatch, tmp_path):
    """按 key 删一条：只少那一条，返回 1；同名 key 的别人不受影响。"""
    _to_temp_profile_db(monkeypatch, tmp_path)
    M.save_profile("家乡", "武汉", user_id="u1")
    M.save_profile("兴趣", "深空摄影", user_id="u1")
    M.save_profile("家乡", "上海", user_id="u2")      # 别人的同名 key

    assert M.delete_profile("家乡", user_id="u1") == 1

    left = {p["key"]: p["value"] for p in M.load_profiles(user_id="u1")}
    assert left == {"兴趣": "深空摄影"}, f"删错了: {left}"
    # 复合主键是 (user_id, key)：别人那条一根汗毛都不能少
    assert M.load_profiles(user_id="u2") == [{"key": "家乡", "value": "上海"}]


def test_delete_missing_profile_returns_zero(monkeypatch, tmp_path):
    """删一个不存在的 key 返回 0、不抛 —— "本来就没有"是正常结果不是失败。

    注意这与 `delete_profile` **不就地 catch** 并不矛盾：SQL 出错会照常抛给
    router 填进 error 字段；返回 0 只表示"没有这一行"。
    """
    _to_temp_profile_db(monkeypatch, tmp_path)
    M.save_profile("家乡", "武汉")
    assert M.delete_profile("从没存在过") == 0
    assert len(M.load_profiles()) == 1


def test_deleted_profile_can_be_saved_again(monkeypatch, tmp_path):
    """删完之后用户再提一次，会被重新记回来 —— 这是**已知且接受**的行为。

    已定决策：不做墓碑。能让画像复活的唯一现实路径就是用户自己重提（助手侧不会
    导致复活：画像删了就不在 prompt 里，它不会再复述）。这条测试把该决策钉住，
    免得将来有人"顺手"加墓碑，却不知道当初为什么不要。
    """
    _to_temp_profile_db(monkeypatch, tmp_path)
    M.save_profile("家乡", "武汉")
    assert M.delete_profile("家乡") == 1
    assert M.load_profiles() == []

    M.save_profile("家乡", "武汉")                    # 用户又说了一次
    assert M.load_profiles() == [{"key": "家乡", "value": "武汉"}]
