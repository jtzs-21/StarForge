"""StarForge Web 界面：uv run --no-sync streamlit run app.py"""
import re
import time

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

# 太空主题样式
st.markdown("""
<style>
    .stApp { background: linear-gradient(180deg, #0b1020 0%, #101b33 100%); }
    h1 { color: #7ec8e3; }
    div[data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(126, 200, 227, 0.15);
        border-radius: 12px;
        padding: 0.75rem;
        margin-bottom: 0.4rem;
    }
    div[data-testid="stMetricValue"] { color: #7ec8e3; }
    .chat-meta { color: #8a9bb5; font-size: 0.8rem; margin-top: 0.3rem; }
</style>
""", unsafe_allow_html=True)

st.title("🔭 StarForge 太空研究 Agent")

# 侧边栏：状态 + 操作
with st.sidebar:
    st.header("📊 状态")
    st.metric("🧠 记忆库记录数", memory_count())
    st.divider()
    if st.button("🗑️ 清空对话", use_container_width=True):
        # 新会话 = 新 thread_id（checkpointer 上下文随之重置）；消息历史清空
        st.session_state.messages = []
        st.session_state.thread_id += 1
        st.rerun()
    st.caption("每轮问答工具调用最多 6 次")

# 会话状态（重跑页面时保留 agent 实例 + 消息）
if "agent" not in st.session_state:
    st.session_state.agent = build_multiagent()
    st.session_state.messages = []
    st.session_state.thread_id = 0
    st.session_state.processing = False

# 显示历史消息（含耗时）
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(linkify(msg["content"]))
        if msg.get("elapsed"):
            st.markdown(f'<div class="chat-meta">⏱️ 耗时 {msg["elapsed"]:.1f}s</div>', unsafe_allow_html=True)

# 输入框（处理中禁用，防重复触发）
if prompt := st.chat_input(
    "问它任何太空问题：木星大红斑是什么 / 今晚在北京看木星 / 查小行星数据…",
    disabled=st.session_state.processing,
):
    # 保持同一 thread_id：跨轮上下文由 checkpointer 保留（图内 summarize 会压缩历史）
    st.session_state.processing = True
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        parts, t0 = [], time.time()
        try:
            for chunk in stream_answer(
                prompt, f"web-{st.session_state.thread_id}", graph=st.session_state.agent
            ):
                parts.append(chunk)
                placeholder.markdown(linkify("".join(parts)))
        except Exception as exc:
            parts.append(f"\n\n⚠️ 处理出错：{exc}")
        finally:
            elapsed = time.time() - t0
            reply = "".join(parts)
            placeholder.markdown(linkify(reply))
            st.caption(f"⏱️ 耗时 {elapsed:.1f}s")
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "elapsed": elapsed}
            )
            st.session_state.processing = False  # 异常也要复位，避免卡死
