import asyncio
import json
import logging
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.sse import KEEPALIVE_COMMENT, format_sse_event

from starforge.config import settings
from starforge.schemas.ask import AskRequest, AskResponse, ThreadsExistRequest
from starforge.orchestration.multiagent import (
    build_multiagent,
    stream_answer,
    delete_thread,
    format_review,
    schedule_prune,
    thread_exists,
)

logger = logging.getLogger("starforge")

router = APIRouter(prefix="/api/ask", tags=["ask"])
_multiagent = None
_ask_gate = None


async def _get_multiagent():
    """懒加载异步图（首个请求时构建 AsyncRedisSaver 持久连接，避免 import 期起事件循环）。"""
    global _multiagent
    if _multiagent is None:
        _multiagent = await build_multiagent()
    return _multiagent


def _gate() -> asyncio.Semaphore:
    """进程级并发闸：同时在跑的回答轮数上界（见 config 的 `max_concurrent_asks`）。"""
    global _ask_gate
    if _ask_gate is None:
        _ask_gate = asyncio.Semaphore(settings.max_concurrent_asks)
    return _ask_gate


def _sse(obj: dict) -> bytes:
    """把一条事件编码成 SSE 线格式。"""
    return format_sse_event(data_str=json.dumps(obj, ensure_ascii=False))


_SSE_HEARTBEAT = KEEPALIVE_COMMENT

_SSE_HEARTBEAT_SECONDS = 15.0


async def _with_heartbeat(agen, every: float):
    """在事件之间的空档里补发心跳，让 SSE 连接不至于被判空闲而掐断。"""
    it = agen.__aiter__()
    pending = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(it.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=every)
            if not done:
                yield _SSE_HEARTBEAT
                continue
            pending = None
            try:
                yield done.pop().result()
            except StopAsyncIteration:
                return
    finally:
        if pending is not None:
            pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration):
                pass
        await agen.aclose()


@router.post("", response_model=AskResponse)
async def ask(req: AskRequest):
    """通用请求：总指挥自动路由（研究/观星/数据/闲聊）。异步 ainvoke + AsyncRedisSaver 持久化。"""
    graph = await _get_multiagent()
    try:
        async with _gate(), asyncio.timeout(settings.answer_deadline_seconds):
            result = await graph.ainvoke(
                {"request": req.request, "user_id": settings.user_id,
                 "request_id": uuid.uuid4().hex, "thread_id": req.thread_id},
                config={
                    "configurable": {"thread_id": req.thread_id},
                    "metadata": {
                        "thread_id": req.thread_id,
                        "user_id": settings.user_id,
                        "request": req.request[:200],
                    },
                },
            )
    except TimeoutError:
        logger.warning("[ask] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
        raise HTTPException(status_code=504, detail="回答超时，已中止本轮") from None
    finally:
        schedule_prune(req.thread_id)
    return AskResponse(
        route=result["next"],
        answer=format_review(
            result["answer"],
            result.get("review_comment", ""),
            bool(result.get("review_pass")),
        ),
        memory_hits=result.get("memory_hits", 0),
    )


@router.post("/stream")
async def ask_stream(req: AskRequest, request: Request):
    """SSE 流式：按 thread_id 挂上下文，逐字推送 agent 回答。"""
    async def gen():
        graph = await _get_multiagent()
        evs = _with_heartbeat(
            stream_answer(req.request, thread_id=req.thread_id, graph=graph),
            _SSE_HEARTBEAT_SECONDS,
        )
        try:
            async with _gate(), asyncio.timeout(settings.answer_deadline_seconds):
                async for ev in evs:
                    if await request.is_disconnected():
                        logger.info("[stream] 客户端断开，中断本轮（on_disconnect=cancel）")
                        break
                    yield _sse(ev) if isinstance(ev, dict) else ev
        except TimeoutError:
            logger.warning("[stream] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
            yield _sse({"error": "回答超时，已中止本轮"})
        except Exception as exc:
            yield _sse({"error": str(exc)})
        finally:
            schedule_prune(req.thread_id)
            await evs.aclose()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/threads/{thread_id}")
async def delete_session(thread_id: str):
    """删除某会话：清掉 Redis checkpoint（前端删除会话时调用）。"""
    ok = await delete_thread(thread_id)
    return {"ok": ok, "thread_id": thread_id}


@router.post("/threads/exists")
async def threads_exist(req: ThreadsExistRequest):
    """批量问"这些会话在后端还有上下文吗"。"""
    return {"exists": {t: await thread_exists(t) for t in req.thread_ids}}

