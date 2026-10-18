"""专家节点的**系统提示词拼装**（离线，不调模型、不触网）。"""

from starforge.orchestration import multiagent
from starforge.orchestration.multiagent import AgentState

CONV = ["用户：我想看今天的天文图", "助手：# 今日天文图（NASA APOD）…M83…"]
PROFILE = [{"key": "兴趣", "value": "天文爱好者"}]


def _run(monkeypatch, *, conversation, profiles, summary="", request="补充一下",
         memory_text=""):
    """拼一次研究员的上下文，返回 `(全部系统提示词, 最后那条消息)`。"""
    monkeypatch.setattr(multiagent, "load_profiles", lambda _uid: profiles)
    state = AgentState(request=request, user_id="u", memory_text=memory_text,
                       summary=summary, conversation=conversation)
    messages = multiagent._prefix_researcher(state, memory=False)
    sys_content = "".join(m.content for m in messages if m.type == "system")
    assert sys_content, "专家没拿到系统提示词"
    return sys_content, messages[-1]

def test_history_survives_a_non_empty_profile(monkeypatch):
    """profile 非空（常态）时对话历史也必须在提示词里。"""
    for profiles in (PROFILE, []):
        content, _ = _run(monkeypatch, conversation=CONV, profiles=profiles)
        assert "我想看今天的天文图" in content, \
            f"profiles={profiles!r} 时系统提示词里没有对话历史：{content[:200]}"
        assert "M83" in content, f"profiles={profiles!r} 时丢了助手上一轮的回答"

def test_memory_and_search_instruction_survive_a_non_empty_profile(monkeypatch):
    """记忆与「必须联网」指令也必须在提示词里（少了模型会自己权衡联网）。"""
    content, _ = _run(monkeypatch, conversation=CONV, profiles=PROFILE,
                      memory_text="木星大红斑是反气旋风暴")
    assert "木星大红斑是反气旋风暴" in content, "长期记忆被丢掉了"
    assert "必须用搜索工具" in content, "「必须联网」的指令被丢掉了"

def test_profile_block_appears_only_when_present(monkeypatch):
    """有画像要带上（别为了修另一个 bug 把这一段整个删掉）；没画像不留空的"画像："表头。"""
    content, _ = _run(monkeypatch, conversation=CONV, profiles=PROFILE)
    assert "天文爱好者" in content

    blank, _ = _run(monkeypatch, conversation=CONV, profiles=[])
    assert "用户相关的画像" not in blank, "没画像时留了空的画像表头"

def test_summary_is_included(monkeypatch):
    """摘要也必须在提示词里（拼裸 conversation 会漏掉摘要）。"""
    content, _ = _run(monkeypatch, conversation=CONV, profiles=PROFILE,
                      summary="用户在追踪木星大红斑的观测历史")
    assert "用户在追踪木星大红斑的观测历史" in content, "摘要没进提示词"

def test_the_question_goes_in_the_user_message(monkeypatch):
    """用户那句问必须走 user 消息，不能塞进 system。"""
    _, user_msg = _run(monkeypatch, conversation=CONV, profiles=PROFILE)
    assert user_msg.type == "human"
    assert user_msg.content == "补充一下"
