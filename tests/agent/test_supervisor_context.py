"""总指挥的对话历史注入：让「它 / 那个 / 帮我查查」这类指代能还原。"""

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from starforge.orchestration.multiagent import _SupervisorContext


class _FakeRequest:
    """只实现 `_SupervisorContext` 用到的字段与方法。"""

    def __init__(self, messages, state):
        self.messages = messages
        self.state = state

    def override(self, **kwargs):
        return _FakeRequest(kwargs.get("messages", self.messages), self.state)


def test_history_is_injected_before_the_current_user_message():
    system = SystemMessage(content="你是总指挥")
    user = HumanMessage(content="帮我查查")
    request = _FakeRequest([system, user], {
        "conversation": ["用户：明晚能看到冥王星吗", "助手：要不要我帮你查查明晚土星、海王星、天王星？"],
        "summary": "",
    })

    out = _SupervisorContext()._rewrite(request)

    assert out.messages[0] is system, "原来的系统提示词不能被顶掉"
    assert out.messages[-1].content == "帮我查查", "当前请求必须保持在最后"
    history = out.messages[-2]
    assert isinstance(history, SystemMessage)
    assert "明晚能看到冥王星吗" in history.content
    assert "本轮任务" in history.content, "要明确历史只用于理解指代"


def test_summary_is_included_even_without_recent_turns():
    request = _FakeRequest([HumanMessage(content="继续")], {
        "conversation": [], "summary": "用户在研究冥王星的可见性",
    })

    out = _SupervisorContext()._rewrite(request)

    assert "用户在研究冥王星的可见性" in out.messages[-2].content


def test_no_history_leaves_request_untouched():
    request = _FakeRequest([HumanMessage(content="你好")], {"conversation": []})
    assert _SupervisorContext()._rewrite(request) is request


def test_tool_round_never_inserts_a_message_in_the_middle():
    """往返之后**不能插入**新消息（会破坏 AI tool_call → Tool 的相邻约束）。"""
    from langchain_core.messages import AIMessage

    system = SystemMessage(content="你是总指挥")
    call = AIMessage(content="", tool_calls=[
        {"name": "transfer_to_researcher", "args": {"task": "查木星"}, "id": "call-1"}])
    tool = ToolMessage(content="已完成", tool_call_id="call-1")
    request = _FakeRequest([system, HumanMessage(content="帮我查查"), call, tool], {
        "conversation": ["用户：明晚能看到冥王星吗", "助手：要不要我帮你查查土星？"],
        "memory_text": "- [今日天文图] 用户偏好英文天体名",
    })

    out = _SupervisorContext()._rewrite(request)

    assert len(out.messages) == 4, [m.type for m in out.messages]
    assert out.messages[2] is call and out.messages[3] is tool, "tool_call 与 Tool 必须相邻"
    # 记忆并进第一条系统消息，位置不变
    assert out.messages[0].content.startswith("你是总指挥")
    assert "今日天文图" in out.messages[0].content, out.messages[0].content


def test_memory_is_reinjected_on_later_turns_but_history_is_not():
    """记忆每轮都要在（串行复合题的第二部分要按标签切片）；历史不重复注入。"""
    from langchain_core.messages import AIMessage

    system = SystemMessage(content="你是总指挥")
    msg = [system, HumanMessage(content="查大红斑和发现者"),
           AIMessage(content="", tool_calls=[
               {"name": "transfer_to_researcher", "args": {"task": "查尺寸"}, "id": "c1"}]),
           ToolMessage(content="1.4 万公里", tool_call_id="c1")]
    request = _FakeRequest(msg, {
        "conversation": ["用户：明晚能看到冥王星吗"],
        "memory_text": "- [今日天文图] 用户偏好英文天体名",
    })

    out = _SupervisorContext()._rewrite(request)

    assert "今日天文图" in out.messages[0].content, "第二轮拿不到记忆，就没法切片"
    assert "明晚能看到冥王星吗" not in out.messages[0].content, "历史不该重复注入"
