import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing

from anyio import CancelScope
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.sse import EventSourceResponse
from starforge.config import settings
from starforge.core.security import require_token
from starforge.core.coordination import ThreadBusy, ask_slot, thread_slot
from starforge.core.errors import CheckpointOutcomeUnknown, CheckpointUnavailable, is_storage_unavailable
from starforge.middleware.logger import bind_context as bind_log_context
from starforge.middleware.logger import reset_context as reset_log_context
from starforge.schemas.ask import AskEvent, AskRequest, AskResponse, ThreadsExistRequest
from starforge.orchestration.checkpoint import staged_turn
from starforge.orchestration.multiagent import (
    DURABILITY,
    build_multiagent,
    build_turn_input,
    stream_answer,
    delete_thread,
    format_review,
    schedule_prune,
    shared_checkpoint,
    thread_exists,
)

logger = logging.getLogger("starforge")

router = APIRouter(prefix="/api/ask", tags=["ask"], dependencies=[Depends(require_token)])
_THREAD_BUSY = "此会话正在处理其他操作，请稍后重试"


def _no_store(response: Response) -> None:
    """逐次生成的流不能被任何中间层落盘（框架默认只给 no-cache）。"""
    response.headers["Cache-Control"] = "no-store"


async def _get_multiagent(request: Request):
    """取进程级图单例：lifespan 里起好的 task，多个请求 await 同一个，不会各建一张。"""
    task = getattr(request.app.state, "graph_task", None)
    if task is None:
        task = request.app.state.graph_task = asyncio.create_task(build_multiagent())
    try:
        # 一个等待者断开不能取消所有请求共用的建图任务。
        return await asyncio.shield(task)
    except Exception:
        if request.app.state.graph_task is task:
            request.app.state.graph_task = None
        raise


def _gate(request: Request) -> asyncio.Semaphore:
    """进程级并发闸：同时在跑的回答轮数上界（见 config 的 `max_concurrent_asks`）。"""
    gate = getattr(request.app.state, "ask_gate", None)
    if gate is None:
        gate = request.app.state.ask_gate = asyncio.Semaphore(settings.max_concurrent_asks)
    return gate


@router.post("", response_model=AskResponse)
async def ask(req: AskRequest, request: Request):
    """通用请求：总指挥自动路由（研究/观星/数据/闲聊）。异步 ainvoke + AsyncRedisSaver 持久化。"""
    request_id = uuid.uuid4().hex
    # 为下游日志绑定本轮请求和会话 ID。
    token = bind_log_context(request_id, req.thread_id)
    try:
        async with asyncio.timeout(settings.answer_deadline_seconds) as deadline, _gate(request):
            graph = await _get_multiagent(request)
            turn, config = build_turn_input(req.request, req.thread_id, request_id, req.history)
            async with thread_slot(request.app, req.thread_id, shared=shared_checkpoint(), answer_timeout=deadline):
                async with ask_slot(request.app), staged_turn(graph) as stage:
                    result = await graph.ainvoke(turn, config=config, durability=DURABILITY)
                    if stage is not None:
                        if result.get("request_id") != request_id or not result.get("answer", "").strip():
                            raise CheckpointUnavailable("本轮回答的最终状态不可用")
                        stage.verify_final(None, result)
                    response = AskResponse(
                        route=result["next"],
                        answer=format_review(
                            result["answer"], result.get("review_comment", ""), bool(result.get("review_pass")),
                        ),
                        memory_hits=result.get("memory_hits", 0),
                    )
    except ThreadBusy:
        raise HTTPException(status_code=409, detail=_THREAD_BUSY) from None
    except TimeoutError:
        logger.warning("[ask] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
        raise HTTPException(status_code=504, detail="回答超时，已中止本轮") from None
    except CheckpointOutcomeUnknown:
        raise
    except Exception as exc:
        if is_storage_unavailable(exc):
            raise CheckpointUnavailable("会话存储暂不可用，请稍后重试") from exc
        raise
    finally:
        reset_log_context(token)
    schedule_prune(req.thread_id, request.app)
    return response


async def _produce_events(req: AskRequest, request: Request, queue: asyncio.Queue):
    token = bind_log_context(uuid.uuid4().hex, req.thread_id)
    terminal = None
    try:
        async with asyncio.timeout(settings.answer_deadline_seconds) as deadline, _gate(request):
            graph = await _get_multiagent(request)
            history = {} if req.history is None else {"history": req.history}
            async with thread_slot(request.app, req.thread_id, shared=shared_checkpoint(), answer_timeout=deadline):
                async with ask_slot(request.app), aclosing(
                    stream_answer(req.request, thread_id=req.thread_id, graph=graph, **history)
                ) as events:
                    async for event in events:
                        if await request.is_disconnected():
                            return
                        if event.get("done") or event.get("error"):
                            terminal = event
                        else:
                            await queue.put(event)
    except ThreadBusy:
        await queue.put({"error": _THREAD_BUSY})
    except TimeoutError:
        logger.warning("[stream] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
        await queue.put({"error": "回答超时，已中止本轮"})
    except Exception as exc:
        if is_storage_unavailable(exc):
            await queue.put({"error": "会话存储暂不可用，请稍后重试"})
        else:
            logger.exception("[stream] 本轮执行失败")
            await queue.put({"error": "服务器内部错误，请稍后重试"})
    else:
        if terminal is not None:
            if terminal.get("done"):
                schedule_prune(req.thread_id, request.app)
            await queue.put(terminal)
    finally:
        reset_log_context(token)


async def _stream_queue(req: AskRequest, request: Request):
    # Tie graph ownership to request teardown, even if FastAPI's SSE producer
    # is cancelled while sending a frame and the iterator is suspended.
    queue = asyncio.Queue(maxsize=1)

    async def produce():
        await _produce_events(req, request, queue)
        await queue.put(None)

    producer = asyncio.create_task(produce())
    try:
        yield queue
    finally:
        with CancelScope(shield=True):
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)


@router.post("/stream", response_class=EventSourceResponse,
             response_model_exclude_none=True, dependencies=[Depends(_no_store)])
async def ask_stream(events: asyncio.Queue = Depends(_stream_queue)) -> AsyncIterator[AskEvent]:
    """逐字推送回答，线格式、心跳与事件校验由 FastAPI 处理。"""
    while (event := await events.get()) is not None:
        yield event


@router.delete("/threads/{thread_id}")
async def delete_session(thread_id: str, request: Request):
    """删除某会话：清掉 Redis checkpoint（前端删除会话时调用）。"""
    try:
        ok = await delete_thread(thread_id, app=request.app)
    except ThreadBusy:
        raise HTTPException(status_code=409, detail=_THREAD_BUSY) from None
    return {"ok": ok, "thread_id": thread_id}


@router.post("/threads/exists")
async def threads_exist(req: ThreadsExistRequest):
    """批量问"这些会话在后端还有上下文吗"。"""
    return {"exists": {t: await thread_exists(t) for t in req.thread_ids}}
