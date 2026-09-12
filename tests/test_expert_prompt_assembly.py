"""专家节点的**系统提示词拼装**（离线，不调模型、不触网）。

**为什么值得单独测**：这类 bug 不会让任何东西报错 —— 提示词里少了几段，
模型只会表现得"笨一点"，所有断言都照样通过。这次真踩到了：

`researcher_node` 原先写成

    ("以下是与用户相关的画像（L3），回答时结合：\\n" + profile_text + "\\n")
    if profile_text else ""
    "以下是长期记忆中的研究结论（历史背景）：\\n"
    f"{memory_text}\\n"
    ...
    "另外参考之前的研究对话：\\n" + history + _replan_note(state)

Python 把它解析成 `A if 条件 else (后面整串相邻字符串字面量)` ——
**else 分支吞掉了它后面所有的拼接**。于是 profile 非空时（有画像的用户，
也就是绝大多数真实用户）系统提示词只剩一行画像：长期记忆、"必须联网"的指令、
**对话历史**、重规划说明全部静默丢失。

现场症状：用户看完一屏天文图后追问"补充一下"，研究员只拿到这四个字，
于是回"我这边没有看到你想补充的上文内容"。
排查方式是读 Redis 里的 checkpoint —— 那一轮 `route=research`、`conversation`
里两条历史都在，说明不是状态丢失，而是**没喂给模型**。

所以这里钉的是"**该在的段落必须在**"，用 monkeypatch 截获提示词原文来断言，
而不是去查代码长什么样。措辞不作为断言对象，只查关键片段在不在。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starforge import multiagent  # noqa: E402
from starforge.multiagent import AgentState, researcher_node  # noqa: E402

CONV = ["用户：我想看今天的天文图", "助手：# 今日天文图（NASA APOD）…M83…"]
PROFILE = [{"key": "兴趣", "value": "天文爱好者"}]


class _FakeAgent:
    """只把 messages 记下来，不调模型。"""

    def __init__(self):
        self.messages = None

    def invoke(self, payload):
        self.messages = payload["messages"]
        # 形状要跟真 agent 一致：researcher_node 会倒着找最后一条有内容的 ai 消息
        return {"messages": [type("M", (), {"type": "ai", "content": "（假回答）"})()]}


def _run(monkeypatch, *, conversation, profiles, summary="", request="补充一下",
         memory_text=""):
    fake = _FakeAgent()
    monkeypatch.setattr(multiagent, "researcher_agent", fake)
    monkeypatch.setattr(multiagent, "researcher_agent_memory", fake)
    monkeypatch.setattr(multiagent, "load_profiles", lambda _uid: profiles)
    state = AgentState(request=request, user_id="u", memory_text=memory_text,
                       summary=summary, conversation=conversation)
    researcher_node(state)
    assert fake.messages, "节点没给 agent 传 messages"
    sys_msg = fake.messages[0]
    assert sys_msg["role"] == "system"
    return sys_msg["content"], fake.messages[1]


def test_history_survives_a_non_empty_profile(monkeypatch):
    """**这条就是本次那个 bug 的回归闸。**

    profile 非空是**常态**（用户有画像），而原写法恰好在这种情况下丢掉全部历史。
    所以断言必须同时覆盖"有画像"和"没画像"两种 —— 只测没画像的那种，
    这个 bug 会安然无恙地躲过去。
    """
    for profiles in (PROFILE, []):
        content, _ = _run(monkeypatch, conversation=CONV, profiles=profiles)
        assert "我想看今天的天文图" in content, \
            f"profiles={profiles!r} 时系统提示词里没有对话历史：{content[:200]}"
        assert "M83" in content, f"profiles={profiles!r} 时丢了助手上一轮的回答"


def test_memory_and_search_instruction_survive_a_non_empty_profile(monkeypatch):
    """同样会被 else 分支吞掉的还有记忆与"必须联网"那条指令。

    少了那条指令，模型会自己权衡要不要搜 —— 而研究类回答没有来源是硬伤
    （证据门控正是为这件事存在的）。
    """
    content, _ = _run(monkeypatch, conversation=CONV, profiles=PROFILE,
                      memory_text="木星大红斑是反气旋风暴")
    assert "木星大红斑是反气旋风暴" in content, "长期记忆被丢掉了"
    assert "必须用搜索工具" in content, "「必须联网」的指令被丢掉了"


def test_profile_is_included_when_present(monkeypatch):
    """有画像时要带上 —— 别为了修 bug 把这一段整个删掉。"""
    content, _ = _run(monkeypatch, conversation=CONV, profiles=PROFILE)
    assert "天文爱好者" in content


def test_no_profile_leaves_no_empty_header(monkeypatch):
    """没画像时不该留一个空的"画像："表头。"""
    content, _ = _run(monkeypatch, conversation=CONV, profiles=[])
    assert "用户相关的画像" not in content


def test_summary_is_included(monkeypatch):
    """对话被压缩成摘要之后，摘要也必须在提示词里。

    原先这里拼的是裸 `conversation`，会漏掉 `state.summary` ——
    另外四个专家节点都走 `_history_text`（它带摘要），只有研究员这一个漏了。
    """
    content, _ = _run(monkeypatch, conversation=CONV, profiles=PROFILE,
                      summary="用户在追踪木星大红斑的观测历史")
    assert "用户在追踪木星大红斑的观测历史" in content, "摘要没进提示词"


def test_replan_note_is_included(monkeypatch):
    """重规划时的修复项也要在 —— 它同样挂在被吞掉的那串拼接末尾。"""
    fake = _FakeAgent()
    monkeypatch.setattr(multiagent, "researcher_agent", fake)
    monkeypatch.setattr(multiagent, "researcher_agent_memory", fake)
    monkeypatch.setattr(multiagent, "load_profiles", lambda _uid: PROFILE)
    state = AgentState(request="补充一下", user_id="u", conversation=CONV,
                       replan_instruction="这一版没有来源，必须调用 search_web")
    researcher_node(state)
    content = fake.messages[0]["content"]
    assert "search_web" in content, "重规划的修复项没进提示词"


def test_the_question_goes_in_the_user_message(monkeypatch):
    """用户那句问必须走 user 消息，不能塞进 system。"""
    _, user_msg = _run(monkeypatch, conversation=CONV, profiles=PROFILE)
    assert user_msg["role"] == "user"
    assert user_msg["content"] == "补充一下"
