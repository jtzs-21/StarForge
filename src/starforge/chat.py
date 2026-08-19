import httpx
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from starforge.config import settings


def _build_llm() -> ChatDeepSeek:
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        temperature=0.3,
        http_client=httpx.Client(trust_env=False),  # 绕代理
    )


def chat_node(state: MessagesState) -> dict:
    """对话工位：把整个消息历史喂给模型，返回新回复。"""
    llm = _build_llm()
    resp = llm.invoke(state["messages"])
    return {"messages": [resp]}


def build_chat():
    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat_node)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    app = build_chat()
    config = {"configurable": {"thread_id": "chat-1"}}   # 同编号 = 同一段对话
    app.invoke(
        {"messages": [{"role": "user", "content": "我叫小明，是一名天文爱好者"}]},
        config=config,
    )
    reply = app.invoke(
        {"messages": [{"role": "user", "content": "我叫什么？我是干什么的？"}]},
        config=config,
    )
    print("模型回答：", reply["messages"][-1].content)
