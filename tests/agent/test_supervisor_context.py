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


def test_tool_round_is_left_alone():
    """工具往返后再插系统消息会破坏 AI tool_call → Tool 的相邻约束，必须原样放过。"""
    request = _FakeRequest(
        [HumanMessage(content="帮我查查"), ToolMessage(content="已完成", tool_call_id="call-1")],
        {"conversation": ["用户：明晚能看到冥王星吗", "助手：要不要我帮你查查土星？"]},
    )
    assert _SupervisorContext()._rewrite(request) is request
