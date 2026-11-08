"""JEV 接线的三条契约（全部离线：不发 HTTP、不调真 LLM）。"""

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
    """钉住 0.85 曲线定档值，防手滑改回拍脑袋值。"""
    assert MA.JEV_MIN_CONF == 0.85
    assert MA.jev_fast_reply(_state(_hint(confidence=0.84)), _FIRST_HOP) is None
    assert MA.jev_fast_reply(_state(_hint(confidence=0.85)), _FIRST_HOP) is not None


def test_fast_reply_compound_falls_back():
    """复合题在 route 下 conf 也高（评测第 4 轮），靠低信兜不住，必须显式回落。"""
    assert MA.jev_fast_reply(_state(_hint(is_compound=True, compound_p=0.9)),
                             _FIRST_HOP) is None


def test_fast_reply_compound_gray_zone_falls_back():
    """灰区 0.2 < p ≤ 0.5 回落（评审第 2 条：漏拆代价不对称）。"""
    assert MA.jev_fast_reply(_state(_hint(compound_p=0.2)), _FIRST_HOP) is not None
    assert MA.jev_fast_reply(_state(_hint(compound_p=0.21)), _FIRST_HOP) is None
    assert MA.jev_fast_reply(_state(_hint(compound_p=0.35)), _FIRST_HOP) is None


def test_fast_reply_requires_explicit_safe_verdict():
    """只认前置门明确给的 safe；unknown/空值一律不许直答。"""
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
    def __init__(self, state, messages, ctx=None):
        self.state = state
        self.messages = messages
        self.runtime = type("R", (), {"context": ctx if ctx is not None else MA.TeamContext()})()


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


def test_synthesize_carries_memory_slice_as_context():
    """快路径顶替的是**总指挥的首调**，context 只能由它自己补 —— 不补就永远是空。

    这条路径不经过 LLM，提示词里"单部分也要填 context"对它完全不生效：
    线上日志里"总指挥没给 context"绝大多数就是这条路径造成的。
    """
    ctx = MA.TeamContext(memory_slice=(
        "- [记忆] 木星大红斑东西长约 24000 公里\n- [记忆] 风速约 430 公里/小时"))
    msg = MA.JevFastPath._synthesize({"request_id": "r", "thread_id": "t"},
                                     {"worker": "researcher", "task": "大红斑多大"}, ctx)
    args = msg.tool_calls[0]["args"]
    assert args["task"] == "大红斑多大"
    assert "24000" in args["context"], f"快路径没把记忆带上: {args}"


def test_synthesize_omits_context_without_memory():
    """没有可给的记忆就别塞空串 —— 空 context 与不填等价，但会多占 token。"""
    msg = MA.JevFastPath._synthesize({"request_id": "r", "thread_id": "t"},
                                     {"worker": "observer", "task": "看土星"},
                                     MA.TeamContext())
    assert "context" not in msg.tool_calls[0]["args"]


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
    """没密钥就不发请求：地址在有也不打，别指望服务端 401 兜底。"""
    monkeypatch.setenv("JEV_API_URL", "https://gateway.test/v1/decisions")
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    assert asyncio.run(JR.classify("你好", {"chat": "闲聊"})) is None


def test_classify_http_failure_returns_none(monkeypatch):
    # 地址与密钥都得给：缺任一项 classify 会在建客户端前就弃权，
    # 那样这个用例会「通过」却根本没走到 HTTP 失败分支（假绿）。
    monkeypatch.setenv("JEV_API_URL", "https://gateway.test/v1/decisions")
    monkeypatch.setenv("JEV_API_KEY", "test-key")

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
    monkeypatch.setenv("JEV_API_URL", "https://gateway.test/v1/decisions")
    monkeypatch.setenv("JEV_API_KEY", "test-key")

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
    """begin_turn 必须清 route_hint/safety_verdict（不清会拿上一轮 hint 顶替本轮）。"""""
    state = MA.AgentState(request="第二个问题", route_hint=_hint(),
                           safety_verdict="safe")
    out = MA.begin_turn_node(state)
    assert out["route_hint"] == {}
    assert out["safety_verdict"] == ""


# ── 冷启动：预热与连接复用 ────────────────────────────────────────────────
# 首个问题失败的原因：JEV 跑在首字之前、超时只有 4s，而新进程的冷 DNS 是秒级的
# （NASA 那边实测过 7.5s），再加上每次调用新建客户端要重做 TLS 握手。

def test_warmup_is_a_noop_without_endpoint(monkeypatch):
    """没配地址 → 直接返回，不发请求、不抛。"""
    monkeypatch.delenv(JR.URL_ENV, raising=False)
    asyncio.run(JR.warmup())          # 不抛就算过


def test_warmup_swallows_a_broken_url(monkeypatch):
    monkeypatch.setenv(JR.URL_ENV, "不是个 URL")
    monkeypatch.setenv(JR.MODE_ENV, "on")
    asyncio.run(JR.warmup())          # 预热失败绝不能影响启动


def test_warmup_is_skipped_when_fastpath_is_off(monkeypatch):
    """关掉快路径时不该还去解析/握手。"""
    monkeypatch.setenv(JR.URL_ENV, "https://example.invalid/api")
    monkeypatch.setenv(JR.MODE_ENV, "off")
    asyncio.run(JR.warmup())


def test_client_is_reused_within_a_loop():
    """同一个事件循环里复用同一个客户端 —— 每次都新建就每次都重做 TLS。"""
    async def go():
        a = JR._client()
        b = JR._client()
        assert a is b
        await JR.close_client()

    asyncio.run(go())


def test_client_is_rebuilt_when_the_loop_changes():
    """换事件循环（测试里每条 `asyncio.run` 就是一个新循环）必须重建，否则跨循环用连接会炸。"""
    async def grab():
        c = JR._client()
        await JR.close_client()
        return c

    first = asyncio.run(grab())
    second = asyncio.run(grab())
    assert first is not second


def test_warmup_posts_a_real_request_not_just_a_head(monkeypatch):
    """预热必须打**真请求**：只 HEAD origin 只热 TLS，热不了服务端推理。

    实测：HEAD 预热后第一次 classify 仍 5.9s（超过 4s 超时 →「不可用」）；
    打一次最小真请求（2.3s）之后，第一次就降到 0.87s。
    """
    posted: list = []

    class _Client:
        async def post(self, url, **kw):
            posted.append((url, kw.get("json")))
            return type("R", (), {"status_code": 200, "json": lambda self: {}})()

        async def head(self, *a, **kw):
            raise AssertionError("不该再用 HEAD 预热 —— 它热不了推理")

    async def go():
        monkeypatch.setenv(JR.URL_ENV, "https://example.test/api")
        monkeypatch.setenv(JR.MODE_ENV, "on")
        monkeypatch.setattr(JR, "api_key", lambda: "k")
        monkeypatch.setattr(JR, "_client", lambda: _Client())
        await JR.warmup()

    asyncio.run(go())

    assert len(posted) == 1, f"应当发一次真请求: {posted}"
    url, body = posted[0]
    assert url == "https://example.test/api", url
    assert body and "questions" in body, f"payload 要能触发推理: {body}"


def test_jev_probe_passes_a_wait_budget(monkeypatch):
    """分诊必须带预算 —— 不带就用 JEV_TIMEOUT（线上配的 8 秒），首字跟着一起等。"""
    seen: dict = {}

    async def fake_classify(request, criteria, **kw):
        seen.update(kw)
        return JR.JevHint(choice="research", confidence=0.9,
                          is_compound=False, compound_p=0.1, model="jev-1.14")

    monkeypatch.setenv("JEV_TIMEOUT", "8")
    monkeypatch.delenv("JEV_BUDGET", raising=False)
    monkeypatch.setattr(MA.jev_router, "classify", fake_classify)

    asyncio.run(MA._jev_probe(MA.AgentState(request="木星大红斑")))
    assert seen.get("timeout") == MA.jev_router.budget() == 2.5, seen
