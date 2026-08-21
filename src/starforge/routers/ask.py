from fastapi import APIRouter

from starforge.schemas.ask import AskRequest, AskResponse
from starforge.multiagent import build_multiagent

router = APIRouter(prefix="/api/ask", tags=["ask"])
multiagent = build_multiagent()


@router.post("", response_model=AskResponse)
def ask(req: AskRequest):
    """通用请求：总指挥自动路由（研究/观星/数据/闲聊）。"""
    result = multiagent.invoke(
        {"request": req.request, "retry_count": 0},
        config={"configurable": {"thread_id": "api-1"}},
    )
    return AskResponse(
        route=result["next"],
        answer=result["answer"],
        memory_hits=result.get("memory_hits", 0),
    )
