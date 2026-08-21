"""StarForge Web 界面：uv run --no-sync streamlit run app.py"""
import re

import streamlit as st

from starforge.memory import memory_count
from starforge.multiagent import build_multiagent


def linkify(text: str) -> str:
    """把裸 URL 转成 markdown 可点击链接（已有 [text](url) 的保持不动）。"""
    links = []

    def _stash(match):
        links.append(match.group(0))
        return f"\x00{len(links) - 1}\x00"

    # ① 先保护已有的 markdown 链接 [text](url)
    text = re.sub(r"\[[^\]]*\]\([^)]*\)", _stash, text)
    # ② 把剩下的裸 URL 转成链接
    text = re.sub(r"(https?://[^\s\)\]\>]+)", r"[\1](\1)", text)
    # ③ 还原被保护的链接
    text = re.sub(r"\x00(\d+)\x00", lambda m: links[int(m.group(1))], text)
    return text

st.set_page_config(page_title="StarForge", page_icon="🔭", layout="wide")
st.title("🔭 StarForge 太空研究 Agent")

# 侧边栏：记忆库状态（每次交互实时刷新）
st.sidebar.title("📊 状态")
st.sidebar.metric("🧠 记忆库记录数", memory_count())

# 会话状态：Agent 实例 + 消息历史（重跑页面时保留）
if "agent" not in st.session_state:
    st.session_state.agent = build_multiagent()
    st.session_state.messages = []

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(linkify(msg["content"]))

# 输入框
if prompt := st.chat_input("问它任何太空问题：木星大红斑是什么 / 今晚在北京看木星 / 查小行星数据…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent 思考中…"):
            result = st.session_state.agent.invoke(
                {"request": prompt, "retry_count": 0},
                config={"configurable": {"thread_id": "web-1"}},
            )
        if result.get("memory_hits", 0) > 0:
            st.caption(f"📚 本回答引用了 {result['memory_hits']} 条历史研究记忆")
        reply = f"**路由：{result['next']}**\n\n{result['answer']}"
        st.markdown(linkify(reply))
        st.session_state.messages.append({"role": "assistant", "content": reply})
