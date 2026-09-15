import json
import logging

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from starforge.config import settings
from starforge.schemas.ask import AskRequest, AskResponse
from starforge.orchestration.multiagent import build_multiagent, stream_answer, delete_thread, format_review

logger = logging.getLogger("starforge")

router = APIRouter(prefix="/api/ask", tags=["ask"])
_multiagent = None


async def _get_multiagent():
    """懒加载异步图（首个请求时构建 AsyncRedisSaver 持久连接，避免 import 期起事件循环）。"""
    global _multiagent
    if _multiagent is None:
        _multiagent = await build_multiagent()
    return _multiagent


@router.post("", response_model=AskResponse)
async def ask(req: AskRequest):
    """通用请求：总指挥自动路由（研究/观星/数据/闲聊）。异步 ainvoke + AsyncRedisSaver 持久化。"""
    result = await (await _get_multiagent()).ainvoke(
        # 按轮字段的重置交给图里的 begin_turn 节点（一处集中，入口不用各记一遍）
        {"request": req.request, "user_id": settings.user_id},
        config={
            "configurable": {"thread_id": req.thread_id},
            "metadata": {
                "thread_id": req.thread_id,
                "user_id": settings.user_id,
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
async def ask_stream(req: AskRequest, request: Request):
    """SSE 流式：按 thread_id 挂上下文，逐字推送 agent 回答。

    客户端断开时**中断本轮**（on_disconnect=cancel）—— 见 gen() 里的说明。
    """
    async def gen():
        try:
            async for ev in stream_answer(req.request, thread_id=req.thread_id):
                # **每个事件后查一次客户端还在不在**（deer-flow 的做法：轮询
                # `request.is_disconnected()` 而不是等 task 抛异常）。
                # 用户关掉页面/刷新时，agent 不该继续把这一轮跑完 —— 一次研究要
                # 联网十几秒、烧掉真实的搜索与模型额度，而没人会看到结果。
                # 断开即中断：跳出循环会让 stream_answer 的异步生成器被关闭，
                # 从而把取消传播进 graph.astream（本轮就此停下）。
                if await request.is_disconnected():
                    logger.info("[stream] 客户端断开，中断本轮（on_disconnect=cancel）")
                    break
                # stream_answer 已产出结构化事件 {status|delta}，原样透传给前端
                yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
        except Exception as exc:
            yield "data: " + json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        # 响应头照 deer-flow：no-cache 防中间层缓存；X-Accel-Buffering 关掉
        # nginx 的响应缓冲 —— 不关的话 SSE 会被攒成一批才发，流式就没了。
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/threads/{thread_id}")
async def delete_session(thread_id: str):
    """删除某会话：清掉 Redis checkpoint（前端删除会话时调用）。"""
    ok = await delete_thread(thread_id)
    return {"ok": ok, "thread_id": thread_id}

