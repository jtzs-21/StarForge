from fastapi import APIRouter

from starforge.schemas.memory import MemoryCountResponse, MemoryDeleteResponse, MemoryListResponse, MemoryProfileResponse, MemorySearchRequest, MemorySearchResponse
from starforge.memory import delete_research, list_research, load_profiles, memory_count, search_research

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
