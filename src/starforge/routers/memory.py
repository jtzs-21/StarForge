from fastapi import APIRouter

from starforge.schemas.memory import MemoryCountResponse, MemoryDeleteResponse, MemoryListResponse, MemoryProfileDeleteResponse, MemoryProfileResponse, MemorySearchRequest, MemorySearchResponse, MemoryTopicDetailResponse, MemoryTopicsResponse
from starforge.sources.memory import (
    delete_profile,
    delete_research,
    list_by_topic,
    list_research,
    list_topics,
    load_profiles,
    memory_count,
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


@router.delete("/delete/profile/{key}", response_model=MemoryProfileDeleteResponse)
def delete_profile_memory(key: str):
    """按 key 删除一条用户画像。

    路径与 `/delete/topic/{topic}` 同构（动词/维度/标识），handler 命名同
    `delete_topic_memory`。带 `response_model=` 是为与本 router 其余端点一致
    （`delete_topic_memory` 是唯一漏掉的那个），并让响应形状受 schema 约束。

    失败时返回 200 + `error`（本 router 既有风格），所以前端除了 `resp.ok`
    还要读 body 的 `error`，否则"删失败"与"本来就没有这条"在响应里分不开。
    """
    try:
        return MemoryProfileDeleteResponse(key=key, deleted=delete_profile(key))
    except Exception as e:
        return MemoryProfileDeleteResponse(key=key, deleted=0, error=str(e))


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
