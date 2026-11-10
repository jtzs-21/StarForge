import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.sse import EventSourceResponse
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeoutError

from starforge.config import settings
from starforge.core.security import require_token
from starforge.core.coordination import ask_slot
from starforge.core.errors import CheckpointUnavailable, is_storage_unavailable
from starforge.middleware.logger import bind_context as bind_log_context
from starforge.middleware.logger import reset_context as reset_log_context
from starforge.schemas.ask import AskEvent, AskRequest, AskResponse, ThreadsExistRequest
from starforge.orchestration.multiagent import (
    DURABILITY,
    build_multiagent,
    stream_answer,
    delete_thread,
    format_review,
    schedule_prune,
    thread_exists,
)

logger = logging.getLogger("starforge")

router = APIRouter(prefix="/api/ask", tags=["ask"], dependencies=[Depends(require_token)])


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
    graph = await _get_multiagent(request)
    request_id = uuid.uuid4().hex
    # 入口绑定一次归属：之后整条链路上的日志（文本与 JSONL）自动带 request_id /
    # thread_id，不再靠每个调用点手写 —— 手写漏一次，那一段事件就成了无主孤儿。
    token = bind_log_context(request_id, req.thread_id)
    try:
        async with asyncio.timeout(settings.answer_deadline_seconds), _gate(request), ask_slot(request.app):
            result = await graph.ainvoke(
                {"request": req.request, "user_id": settings.user_id,
                 "request_id": request_id, "thread_id": req.thread_id},
                config={
                    "configurable": {"thread_id": req.thread_id},
                    "metadata": {
                        "thread_id": req.thread_id,
                        "user_id": settings.user_id,
                        "request": req.request[:200],
                    },
                },
                durability=DURABILITY,
            )
    except TimeoutError:
        logger.warning("[ask] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
        raise HTTPException(status_code=504, detail="回答超时，已中止本轮") from None
    except Exception as exc:
        if is_storage_unavailable(exc):
            raise CheckpointUnavailable("会话存储暂不可用，请稍后重试") from exc
        raise
    finally:
        reset_log_context(token)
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


@router.post("/stream", response_class=EventSourceResponse,
             response_model_exclude_none=True, dependencies=[Depends(_no_store)])
async def ask_stream(req: AskRequest, request: Request) -> AsyncIterator[AskEvent]:
    """SSE 流式：按 thread_id 挂上下文，逐字推送 agent 回答。

    线格式、空档里补 `: ping` 的心跳、`/docs` 里的流式契约都交给框架，
    这里只产出事件；每个事件按 `AskEvent` 校验后再发。
    """
    try:
        graph = await _get_multiagent(request)
        request_id = uuid.uuid4().hex
        token = bind_log_context(request_id, req.thread_id)
        try:
            async with asyncio.timeout(settings.answer_deadline_seconds), _gate(request), ask_slot(request.app):
                async with aclosing(
                    stream_answer(req.request, thread_id=req.thread_id, graph=graph)
                ) as evs:
                    async for ev in evs:
                        if await request.is_disconnected():
                            logger.info("[stream] 客户端断开，中断本轮（on_disconnect=cancel）")
                            break
                        yield ev
        finally:
            reset_log_context(token)
    except TimeoutError:
        logger.warning("[stream] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
        yield {"error": "回答超时，已中止本轮"}
    except (CheckpointUnavailable, RedisConnectionError, RedisTimeoutError):
        yield {"error": "会话存储暂不可用，请稍后重试"}
    except Exception as exc:
        if is_storage_unavailable(exc):
            yield {"error": "会话存储暂不可用，请稍后重试"}
        else:
            yield {"error": str(exc)}
    finally:
        schedule_prune(req.thread_id)


@router.delete("/threads/{thread_id}")
async def delete_session(thread_id: str):
    """删除某会话：清掉 Redis checkpoint（前端删除会话时调用）。"""
    ok = await delete_thread(thread_id)
    return {"ok": ok, "thread_id": thread_id}


@router.post("/threads/exists")
async def threads_exist(req: ThreadsExistRequest):
    """批量问"这些会话在后端还有上下文吗"。"""
    return {"exists": {t: await thread_exists(t) for t in req.thread_ids}}
