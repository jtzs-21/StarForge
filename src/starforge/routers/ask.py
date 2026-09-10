import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from starforge.auth import current_active_user
from starforge.schemas.ask import AskRequest, AskResponse
from starforge.multiagent import build_multiagent, stream_answer, delete_thread, format_review

router = APIRouter(prefix="/api/ask", tags=["ask"])
_multiagent = None


async def _get_multiagent():
    """懒加载异步图（首个请求时构建 AsyncRedisSaver 持久连接，避免 import 期起事件循环）。"""
    global _multiagent
    if _multiagent is None:
        _multiagent = await build_multiagent()
    return _multiagent


def _scoped_thread(user_id: str, thread_id: str) -> str:
    """线程 id 加用户前缀：隔离不同用户的会话（防互相读/删）。thread_id 来自前端 sessionStorage。"""
    return f"{user_id}:{thread_id}"


@router.post("", response_model=AskResponse)
async def ask(req: AskRequest, user=Depends(current_active_user)):
    """通用请求：总指挥自动路由（研究/观星/数据/闲聊）。异步 ainvoke + AsyncRedisSaver 持久化。"""
    result = await (await _get_multiagent()).ainvoke(
        # 重置评审字段，避免上一轮遗留的评语被拼到本轮回答（状态按 thread 持久化）
        {"request": req.request, "user_id": str(user.id),
         "review_pass": False, "review_comment": ""},
        config={
            "configurable": {"thread_id": _scoped_thread(str(user.id), req.thread_id)},
            "metadata": {
                "thread_id": req.thread_id,
                "user_id": str(user.id),
                "request": req.request[:200],
            },
        },
    )
    return AskResponse(
        route=result["next"],
        # 必须传 review_pass：漏传走默认值 False，会把「通过」那轮的评语也拼上
        answer=format_review(
            result["answer"],
            result.get("review_comment", ""),
            bool(result.get("review_pass")),
        ),
        memory_hits=result.get("memory_hits", 0),
    )


@router.post("/stream")
async def ask_stream(req: AskRequest, user=Depends(current_active_user)):
    """SSE 流式：按 thread_id 挂上下文，逐字推送 agent 回答（HTML 前端用）。"""
    scoped = _scoped_thread(str(user.id), req.thread_id)

    async def gen():
        try:
            async for ev in stream_answer(req.request, thread_id=scoped):
                # stream_answer 已产出结构化事件 {status|delta}，原样透传给前端
                yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
        except Exception as exc:
            yield "data: " + json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.delete("/threads/{thread_id}")
async def delete_session(thread_id: str, user=Depends(current_active_user)):
    """删除某会话：清掉 Redis checkpoint（前端删除会话时调用）。只删当前用户的。"""
    scoped = _scoped_thread(str(user.id), thread_id)
    ok = await delete_thread(scoped)
    return {"ok": ok, "thread_id": thread_id, "user_id": str(user.id)}

