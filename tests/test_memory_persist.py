"""记忆隔离开关 `_MEMORY_PERSIST` / `set_memory_persistence` 的测试。

这是"测评答案不沉淀进长期记忆库"（A 方案）的关键：关闭时 _memory_creator_worker /
_memory_updater_worker / profile_updater_node 必须直接跳过，不写任何东西。
若改坏（比如忘了开关判断），测评又会把答案写进 Milvus → 下次命中记忆→不联网→失真。

**接缝换过四次**，接缝本身不是被测对象，测的意图始终是"关闭不写 / 开启要写"：
1. `memory_creator_agent`（LLM agent）；
2. `extract_memories` + `save_research(infer=False)`（自建提炼）；
3. `save_research`（提炼回到 mem0 的 `add(infer=True)` 内部）；
4. **回到 `memory_creator_agent` / `memory_updater_agent`**（2026-09-12 恢复压缩层）。

> ⚠️ **这个文件曾经真的污染过生产库。** 接缝换成 3 的时候，worker 直接调
> `save_research`，而测试桩打在 `ma.save_research` 上 —— 换回 agent 后桩失效，
> 测试**真的跑了 LLM agent 并往生产集合写了 4 条**（245 → 249），
> 事后按 id 手工清掉。所以下面两个 agent **必须**被打桩，且桩要断言"被调用了几次"：
> 桩只要失效，就不再是"测试通过"而是"生产库被写"。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import starforge.multiagent as ma  # noqa: E402
import starforge.memory as M  # noqa: E402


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


def test_switch_toggle():
    ma.set_memory_persistence(False)
    assert ma._MEMORY_PERSIST is False
    ma.set_memory_persistence(True)
    assert ma._MEMORY_PERSIST is True
    ma._MEMORY_PERSIST = True  # 恢复，避免污染其它测试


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
    """来源必须仍然写到主题级（阶段 7），不能因为回到 agent 就丢了。

    原先 142 条记忆里 130 条 sources 为空 —— 回答里明明有来源小节。
    """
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
    """更新记忆**不删任何东西** —— 交给 mem0 自己去重。

    这是 mem0 时代的做法：`memory_save` 工具本体只有 `save_research(topic, content)`，
    updater agent 说"覆盖存入"，机制上只是再用同一个 topic 落一次。
    "更新"由 mem0 自己的两层实现（Phase 1 取已有记忆喂给提炼 LLM + 写入前 md5 去重）。

    `delete_research(topic)` 是中间那段"剥离 mem0 直连 Milvus"时期才有的
    —— 那时没有去重层，只能先删后写。**那是替代方案，不是原始行为。**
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

    "0 条"的判断与日志在 `memory_save` 工具里（只有它拿得到 `save_research`
    的返回值；上层隔着一次 agent 调用看不到）。这里锁住它不抛异常 ——
    工具抛异常会让整个 agent 轨迹失败。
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
