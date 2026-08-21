from fastapi import APIRouter

from starforge.schemas.memory import MemoryCountResponse, MemorySearchRequest, MemorySearchResponse
from starforge.memory import memory_count, search_research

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
