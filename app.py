"""StarForge Web 界面：uv run --no-sync streamlit run app.py"""
import re

import streamlit as st

from starforge.memory import memory_count
from starforge.multiagent import build_multiagent, stream_answer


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
    st.session_state.processing = False  # 防止重复触发标志

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(linkify(msg["content"]))

# 输入框（用 processing 标志防止重复触发）
if prompt := st.chat_input("问它任何太空问题：木星大红斑是什么 / 今晚在北京看木星 / 查小行星数据…"):
    if not st.session_state.processing:
        st.session_state.processing = True
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            reply = st.write_stream(
                stream_answer(prompt, "web-1", graph=st.session_state.agent)
            )
            st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.processing = False
