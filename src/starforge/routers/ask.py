import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, aclosing, asynccontextmanager

from anyio import CancelScope
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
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


def start_graph(app: FastAPI) -> asyncio.Task:
    """启动进程共享的建图任务，失败后由下一轮重试。"""
    task = app.state.graph_task = asyncio.create_task(build_multiagent())

    def clear_failed(finished: asyncio.Task) -> None:
        # 所有等待者都可能已经超时，清理不能依赖仍在等待的请求。
        if (finished.cancelled() or finished.exception() is not None) and app.state.graph_task is finished:
            app.state.graph_task = None

    task.add_done_callback(clear_failed)
    return task


async def _get_multiagent(request: Request):
    """复用启动预热或前一轮开始的建图任务。"""
    app = request.app
    if getattr(app.state, "checkpoint_closing", False):
        raise CheckpointUnavailable("会话服务正在关闭，请稍后重试")
    task = getattr(app.state, "graph_task", None)
    if task is None:
        task = start_graph(app)
    try:
        # 请求超时或断开时，只取消自己的等待。
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if not task.cancelled() or asyncio.current_task().cancelling():
            raise
        raise CheckpointUnavailable("会话图初始化已中止，请稍后重试") from None


def _gate(request: Request) -> asyncio.Semaphore:
    """进程级并发闸：同时在跑的回答轮数上界（见 config 的 `max_concurrent_asks`）。"""
    gate = getattr(request.app.state, "ask_gate", None)
    if gate is None:
        gate = request.app.state.ask_gate = asyncio.Semaphore(settings.max_concurrent_asks)
    return gate


@asynccontextmanager
async def _answer_graph(request: Request, seconds: float):
    """同一份预算覆盖排队、共享初始化和回答执行。"""
    async with asyncio.timeout(seconds) as deadline, _gate(request):
        graph = await _get_multiagent(request)
        yield graph, deadline


@router.post("", response_model=AskResponse)
async def ask(req: AskRequest, request: Request):
    """通用请求：总指挥自动路由（研究/观星/数据/闲聊）。异步 ainvoke + AsyncRedisSaver 持久化。"""
    request_id = uuid.uuid4().hex
    seconds = settings.answer_deadline_seconds
    # 为下游日志绑定本轮请求和会话 ID。
    token = bind_log_context(request_id, req.thread_id)
    try:
        async with _answer_graph(request, seconds) as (graph, deadline):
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
        logger.warning("[ask] 超出每轮墙钟上界 %ss，中止", seconds)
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
    request_id = uuid.uuid4().hex
    seconds = settings.answer_deadline_seconds
    token = bind_log_context(request_id, req.thread_id)
    terminal = None
    committed = False
    try:
        async with AsyncExitStack() as execution:
            graph, deadline = await execution.enter_async_context(_answer_graph(request, seconds))
            history = {} if req.history is None else {"history": req.history}
            await execution.enter_async_context(thread_slot(
                request.app, req.thread_id, shared=shared_checkpoint(), answer_timeout=deadline,
            ))
            await execution.enter_async_context(ask_slot(request.app))

            async def on_commit():
                nonlocal committed
                committed = True
                # The graph has published its checkpoint. Final body frames
                # may wait on the client without holding any execution slots.
                await execution.aclose()
                schedule_prune(req.thread_id, request.app)

            async with aclosing(stream_answer(
                req.request, thread_id=req.thread_id, graph=graph, on_commit=on_commit, **history,
            )) as events:
                async for event in events:
                    if await request.is_disconnected():
                        return
                    if event.get("done") or event.get("error"):
                        terminal = event
                    else:
                        await queue.put(event)
    except ThreadBusy:
        await queue.put({"error": _THREAD_BUSY, "outcome": "uncommitted"})
    except CheckpointOutcomeUnknown as exc:
        await queue.put({"error": str(exc), "outcome": "unknown", "request_id": exc.request_id})
    except Exception as exc:
        if committed:
            logger.exception("[stream] 已提交的本轮未完整发送")
            await queue.put({"error": "本轮已保存，回答未完整送达", "outcome": "committed", "request_id": request_id})
        elif isinstance(exc, TimeoutError):
            logger.warning("[stream] 超出每轮墙钟上界 %ss，中止", seconds)
            await queue.put({"error": "回答超时，已中止本轮", "outcome": "uncommitted"})
        elif is_storage_unavailable(exc):
            await queue.put({"error": "会话存储暂不可用，请稍后重试", "outcome": "uncommitted"})
        else:
            logger.exception("[stream] 本轮执行失败")
            await queue.put({"error": "服务器内部错误，请稍后重试"})
    else:
        if terminal is not None:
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
