"""JEV 接线的三条契约（全部离线：不发 HTTP、不调真 LLM）。

1. **顶替判定**（`jev_fast_reply` 纯函数）：五路回落缺一不可 —— 无 hint / 要拆 /
   低信 / 未知 worker / 非首跳，任一不满足就必须回总指挥原路径；
2. **传输层永不抛**（`classify`）：key 未配、HTTP 失败 → None —— 分诊是可选加速，
   把异常放出去会把安全门×记忆的并行窗口带崩；
3. **窗口第三路**（`_jev_probe`）：标签 → worker 映射、即便 classify 违约抛出
   也只回落空 hint。
"""

import asyncio

from langchain_core.messages import ToolMessage

import starforge.orchestration.jev_router as JR
import starforge.orchestration.multiagent as MA


def _hint(**kw) -> dict:
    base = {"worker": "researcher", "confidence": 0.93,
            "is_compound": False, "compound_p": 0.02}
    base.update(kw)
    return base


def _state(hint: dict, verdict: str = "safe") -> dict:
    return {"request": "木星大红斑为什么是红色的",
            "route_hint": hint, "safety_verdict": verdict}


_FIRST_HOP = [type("H", (), {"content": "你好"})()]          # 尚无工具往返
_AFTER_TOOL = _FIRST_HOP + [ToolMessage(content="专家答复", tool_call_id="t1")]


# ── 1. 顶替判定：五路回落 ───────────────────────────────────────────────────

def test_fast_reply_high_conf_first_hop_builds_transfer():
    out = MA.jev_fast_reply(_state(_hint()), _FIRST_HOP)
    assert out == {"worker": "researcher",
                   "task": "木星大红斑为什么是红色的"}  # task 用原话（_task_text 同源）


def test_fast_reply_low_conf_falls_back():
    """0.85 是覆盖率曲线定的（三档全部 100% 直答、0.85 才让复合残留归零）——
    钉住防手滑回拍脑袋值。"""
    assert MA.JEV_MIN_CONF == 0.85
    assert MA.jev_fast_reply(_state(_hint(confidence=0.84)), _FIRST_HOP) is None
    assert MA.jev_fast_reply(_state(_hint(confidence=0.85)), _FIRST_HOP) is not None


def test_fast_reply_compound_falls_back():
    """复合题在 route 下 conf 也高（评测第 4 轮），靠低信兜不住，必须显式回落。"""
    assert MA.jev_fast_reply(_state(_hint(is_compound=True, compound_p=0.9)),
                             _FIRST_HOP) is None


def test_fast_reply_compound_gray_zone_falls_back():
    """灰区 0.2 < p ≤ 0.5 回落（评审第 2 条：漏拆代价不对称）。

    边界：0.2 恰好允许（强单意图证据），0.21 就回落 —— 已知 4 道漏判里
    noul=0.31/0.35/0.35 的三道被这条拦下。
    """
    assert MA.jev_fast_reply(_state(_hint(compound_p=0.2)), _FIRST_HOP) is not None
    assert MA.jev_fast_reply(_state(_hint(compound_p=0.21)), _FIRST_HOP) is None
    assert MA.jev_fast_reply(_state(_hint(compound_p=0.35)), _FIRST_HOP) is None


def test_fast_reply_requires_explicit_safe_verdict():
    """只认前置门的明确 safe：解析失败按 safe 放行的是 unknown —— 那条路上
    没有 supervisor 红线复核兜底，不许直答（评审第 3 条）。"""
    assert MA.jev_fast_reply(_state(_hint(), verdict="unknown"), _FIRST_HOP) is None
    assert MA.jev_fast_reply(_state(_hint(), verdict=""), _FIRST_HOP) is None
    assert MA.jev_fast_reply(_state(_hint(), verdict="safe"), _FIRST_HOP) is not None


def test_fast_reply_missing_or_unknown_hint_falls_back():
    assert MA.jev_fast_reply(_state({}), _FIRST_HOP) is None          # JEV 不可用
    assert MA.jev_fast_reply(_state(_hint(worker="wizard")), _FIRST_HOP) is None


def test_fast_reply_second_hop_does_not_consume_hint():
    """hint 只该作用首跳；工具结果回来后的收尾/续派照常由 LLM 决定。"""
    assert MA.jev_fast_reply(_state(_hint()), _AFTER_TOOL) is None


def test_fast_reply_reads_pydantic_agent_state():
    state = MA.AgentState(request="你好", route_hint=_hint(), safety_verdict="safe")
    out = MA.jev_fast_reply(state, _FIRST_HOP)
    assert out and out["worker"] == "researcher" and out["task"] == "你好"


# ── middleware 的短路行为 ──────────────────────────────────────────────────

class _Req:
    def __init__(self, state, messages):
        self.state = state
        self.messages = messages


def test_wrap_short_circuits_with_hint_and_calls_handler_without():
    mw = MA.JevFastPath()
    called = []

    def handler(req):
        called.append(1)
        return "LLM"

    assert mw.wrap_model_call(_Req(_state(_hint()), _FIRST_HOP), handler) != "LLM"
    assert not called, "高信首跳不该调 handler（LLM 白叫）"
    assert mw.wrap_model_call(_Req(_state({}), _FIRST_HOP), handler) == "LLM"
    assert called == [1]


def test_synthesize_emits_tool_call_shape():
    msg = MA.JevFastPath._synthesize({"request_id": "r", "thread_id": "t"},
                                     {"worker": "observer", "task": "看土星"})
    tc = msg.tool_calls[0]
    assert tc["name"] == "transfer_to_observer"
    assert tc["args"] == {"task": "看土星"}
    assert tc["type"] == "tool_call" and tc["id"]


def test_shadow_mode_judges_but_does_not_short_circuit(monkeypatch):
    """shadow：判定照跑（数据收集），但 handler 照常调用（用户体验零变化）。"""
    monkeypatch.setenv("JEV_FASTPATH_MODE", "shadow")
    mw = MA.JevFastPath()
    called = []

    def handler(req):
        called.append(1)
        return "LLM"

    out = mw.wrap_model_call(_Req(_state(_hint()), _FIRST_HOP), handler)
    assert out == "LLM" and called == [1], "shadow 不许顶替"
    # 对照：on 模式同一输入顶替
    monkeypatch.setenv("JEV_FASTPATH_MODE", "on")
    assert mw.wrap_model_call(_Req(_state(_hint()), _FIRST_HOP), handler) != "LLM"


# ── 2. 传输层永不抛 ────────────────────────────────────────────────────────

def test_classify_without_key_returns_none(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert asyncio.run(JR.classify("你好", {"chat": "闲聊"})) is None


def test_classify_http_failure_returns_none(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "tsk_test")

    class BoomClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **kw):
            raise RuntimeError("network down")

    monkeypatch.setattr(JR.httpx, "AsyncClient", BoomClient)
    assert asyncio.run(JR.classify("你好", {"chat": "闲聊"})) is None  # 永不抛


# ── 3. 窗口第三路 ──────────────────────────────────────────────────────────

def test_jev_probe_maps_label_to_worker(monkeypatch):
    async def fake_classify(request, criteria, **kw):
        assert request == "木星大红斑" and "research" in criteria
        return JR.JevHint(choice="research", confidence=0.9,
                          is_compound=False, compound_p=0.1,
                          model="jev-1.13.0")

    monkeypatch.setattr(MA.jev_router, "classify", fake_classify)
    out = asyncio.run(MA._jev_probe(MA.AgentState(request="木星大红斑")))
    assert out == {"route_hint": {"worker": "researcher", "confidence": 0.9,
                                  "is_compound": False, "compound_p": 0.1}}


def test_jev_probe_swallows_broken_classify(monkeypatch):
    """即便 classify 违约抛出，第三路也只回落空 hint —— 窗口的门×记忆不许被带崩。"""
    async def boom(*a, **kw):
        raise RuntimeError("contract violated")

    monkeypatch.setattr(MA.jev_router, "classify", boom)
    assert asyncio.run(MA._jev_probe(MA.AgentState(request="你好"))) == {}


def test_jev_probe_rejects_unknown_label(monkeypatch):
    async def weird(*a, **kw):
        return JR.JevHint(choice="wizard", confidence=0.99,
                          is_compound=False, compound_p=0.01,
                          model="jev-1.13.0")

    monkeypatch.setattr(MA.jev_router, "classify", weird)
    assert asyncio.run(MA._jev_probe(MA.AgentState(request="你好"))) == {}


def test_classify_off_mode_skips_request(monkeypatch):
    """off：classify 在函数开头短路，连 HTTP 客户端都不建。"""
    monkeypatch.setenv("JEV_FASTPATH_MODE", "off")
    monkeypatch.setenv("TYPESAFE_API_KEY", "tsk_x")

    class NoNetwork:
        def __init__(self, *a, **kw):
            raise AssertionError("off 模式不该初始化 HTTP 客户端")

    monkeypatch.setattr(JR.httpx, "AsyncClient", NoNetwork)
    assert asyncio.run(JR.classify("你好", {"chat": "闲聊"})) is None
    # 开关解析：缺省按产品默认 on；非法值按 shadow（写错只许保守、不许增强）
    monkeypatch.delenv("JEV_FASTPATH_MODE")
    assert JR.fastpath_mode() == "on"
    monkeypatch.setenv("JEV_FASTPATH_MODE", "banana")
    assert JR.fastpath_mode() == "shadow"


# ── 跨轮状态重置（checkpoint 按 thread 持久化，eval 每题独立会话测不出） ────

def test_begin_turn_resets_jev_fields():
    """`begin_turn` 是每轮唯一的重置点。JEV 失败那轮 `_jev_probe` 返回 {}（无
    route_hint 键 → 按键合并不覆盖），上一轮的 hint 若不清会拿去顶替本轮请求
    （本轮门照常给 safe，双门看着全满足）。"""
    state = MA.AgentState(request="第二个问题", route_hint=_hint(),
                           safety_verdict="safe")
    out = MA.begin_turn_node(state)
    assert out["route_hint"] == {}
    assert out["safety_verdict"] == ""
