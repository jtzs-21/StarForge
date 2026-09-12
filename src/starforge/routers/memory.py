from fastapi import APIRouter

from starforge.schemas.memory import MemoryCountResponse, MemoryDeleteResponse, MemoryListResponse, MemoryProfileResponse, MemorySearchRequest, MemorySearchResponse, MemoryTopicDetailResponse, MemoryTopicsResponse
from starforge.memory import (
    delete_research,
    list_by_topic,
    list_research,
    list_topics,
    load_profiles,
    load_working_memory,
    memory_count,
    save_working_memory,
    search_research,
)

router = APIRouter(prefix="/api/memory", tags=["memory"])


@router.get("/count", response_model=MemoryCountResponse)
def count():
    """返回长期记忆库当前记录数。"""
    try:
        return MemoryCountResponse(memory_count=memory_count())
    except Exception as exc:
        return MemoryCountResponse(memory_count=-1, error=str(exc)[:100])


@router.post("/search", response_model=MemorySearchResponse)
def search(req: MemorySearchRequest):
    """按语义检索长期记忆。"""
    try:
        hits = search_research(req.query, req.limit)
        return MemorySearchResponse(hits=[h["entity"] for h in hits])
    except Exception as exc:
        return MemorySearchResponse(hits=[], error=str(exc)[:100])

@router.delete("/delete/topic/{topic}")
def delete_topic_memory(topic: str):
    """按主题删除记忆。"""
    try:
        delete_count = delete_research(topic)
        return MemoryDeleteResponse(topic=topic,deleted=delete_count)
    except Exception as e:
        return MemoryDeleteResponse(topic=topic,deleted=0,error=str(e))


@router.get("/profiles", response_model=MemoryProfileResponse)
def profiles():
    """返回用户画像（L3）。"""
    try:
        return MemoryProfileResponse(profiles=load_profiles())
    except Exception as exc:
        return MemoryProfileResponse(profiles=[], error=str(exc)[:100])


@router.get("/list", response_model=MemoryListResponse)
def list_memories():
    """列出记忆库全部记忆。"""
    try:
        mems = list_research()
        return MemoryListResponse(memories=mems, total=len(mems))
    except Exception as exc:
        return MemoryListResponse(memories=[], total=0, error=str(exc)[:100])


@router.get("/topics", response_model=MemoryTopicsResponse)
def topics():
    """列出记忆库所有主题及条数（供下拉框）。"""
    try:
        topics = list_topics()
        return MemoryTopicsResponse(topics=topics, total=len(topics))
    except Exception as exc:
        return MemoryTopicsResponse(topics=[], total=0, error=str(exc)[:100])


@router.get("/working-memory")
def working_memory():
    """跨会话工作记忆（summary + 待跟进话题）。

    与长期记忆不同：它**始终注入** system prompt，不依赖检索命中——
    补的是"换了会话就不知道刚才在聊什么"这个洞。
    """
    try:
        wm = load_working_memory()
        return {"summary": wm["summary"], "open_topics": wm["open_topics"],
                "updated_at": wm["updated_at"], "error": None}
    except Exception as exc:
        return {"summary": "", "open_topics": [], "updated_at": 0.0, "error": str(exc)[:100]}


@router.delete("/working-memory")
def reset_working_memory():
    """清空工作记忆（用户显式重置跨会话上下文）。

    注意删除会话（DELETE /api/ask/threads/{id}）**不会**清它——两者作用域不同：
    前者是单个会话，后者是跨会话的当前状态。
    """
    try:
        save_working_memory("", [])
        return {"ok": True, "error": None}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:100]}


@router.get("/topic/{topic}", response_model=MemoryTopicDetailResponse)
def topic_detail(topic: str):
    """列出指定主题的记忆明细。"""
    try:
        d = list_by_topic(topic)
        return MemoryTopicDetailResponse(
            topic=topic,
            memories=d["memories"],
            total=len(d["memories"]),
            sources=d["sources"],
            sources_updated_at=d["sources_updated_at"],
            sources_stale=d["sources_stale"],
        )
    except Exception as exc:
        return MemoryTopicDetailResponse(topic=topic, memories=[], total=0, error=str(exc)[:100])
