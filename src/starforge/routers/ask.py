import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.sse import KEEPALIVE_COMMENT, format_sse_event
from langgraph.types import Overwrite

from starforge.config import settings
from starforge.schemas.ask import AskRequest, AskResponse, ThreadsExistRequest
from starforge.orchestration.multiagent import (
    build_multiagent, stream_answer, delete_thread, format_review,
    schedule_prune, thread_exists,
)

logger = logging.getLogger("starforge")
router = APIRouter(prefix="/api/ask", tags=["ask"])
_multiagent = None
_init_lock = asyncio.Lock()
_ask_gate = None
_thread_locks: dict[str, tuple[asyncio.Lock, int]] = {}


def reset_runtime() -> None:
    """应用关闭后丢弃图和事件循环绑定的并发闸。"""
    global _multiagent, _ask_gate, _init_lock
    _multiagent = None
    _ask_gate = None
    _init_lock = asyncio.Lock()


async def _get_multiagent():
    """懒加载并复用唯一的异步图。"""
    global _multiagent
    if _multiagent is None:
        async with _init_lock:
            if _multiagent is None:
                _multiagent = await build_multiagent()
    return _multiagent


@asynccontextmanager
async def _session_guard(thread_id: str):
    """串行化同会话的写入，并在最后一个等待者离开时回收锁。"""
    if sum(count for _, count in _thread_locks.values()) >= settings.max_pending_asks:
        raise HTTPException(status_code=429, detail="服务繁忙，请稍后重试")
    lock, count = _thread_locks.get(thread_id, (asyncio.Lock(), 0))
    _thread_locks[thread_id] = (lock, count + 1)
    try:
        async with lock:
            yield
    finally:
        _, count = _thread_locks[thread_id]
        if count == 1:
            del _thread_locks[thread_id]
        else:
            _thread_locks[thread_id] = (lock, count - 1)


def _gate() -> asyncio.Semaphore:
    """返回进程级回答并发闸门。"""
    global _ask_gate
    if _ask_gate is None:
        _ask_gate = asyncio.Semaphore(max(1, settings.max_concurrent_asks))
    return _ask_gate


def _sse(obj: dict) -> bytes:
    """编码一条 JSON SSE 事件。"""
    return format_sse_event(data_str=json.dumps(obj, ensure_ascii=False))


_SSE_HEARTBEAT = KEEPALIVE_COMMENT
_SSE_HEARTBEAT_SECONDS = 15.0


async def _with_heartbeat(agen, every: float, *, deadline: float | None = None):
    """在绝对截止时间内读取上游并补心跳，关闭时取消在途读取。"""
    it = agen.__aiter__()
    loop = asyncio.get_running_loop()
    pending = None
    try:
        while True:
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                raise TimeoutError
            if pending is None:
                pending = asyncio.ensure_future(it.__anext__())
            wait = every if remaining is None else min(every, remaining)
            done, _ = await asyncio.wait({pending}, timeout=wait)
            if not done:
                if deadline is not None and loop.time() >= deadline:
                    raise TimeoutError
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


def _input(req: AskRequest) -> dict:
    """生成本轮输入，编辑重发时明确替换历史及摘要。"""
    data = {"request": req.request, "user_id": settings.user_id,
            "request_id": uuid.uuid4().hex, "thread_id": req.thread_id}
    if req.history is not None:
        data.update(conversation=Overwrite([
            f"{'用户' if m.role == 'user' else '助手'}：{m.content}" for m in req.history
        ]), summary="")
    return data


@router.post("", response_model=AskResponse)
async def ask(req: AskRequest):
    """在总时间预算内执行一次非流式回答。"""
    try:
        async with asyncio.timeout(settings.answer_deadline_seconds):
            async with _session_guard(req.thread_id), _gate():
                graph = await _get_multiagent()
                result = await graph.ainvoke(
                    _input(req),
                    config={"configurable": {"thread_id": req.thread_id},
                            "metadata": {"thread_id": req.thread_id,
                                         "user_id": settings.user_id,
                                         "request": req.request[:200]}},
                )
                schedule_prune(req.thread_id)
    except TimeoutError:
        raise HTTPException(status_code=504, detail="回答超时，已中止本轮") from None
    return AskResponse(
        route=result["next"],
        answer=format_review(result["answer"], result.get("review_comment", ""),
                             bool(result.get("review_pass"))),
        memory_hits=result.get("memory_hits", 0),
    )


@router.post("/stream")
async def ask_stream(req: AskRequest, request: Request):
    """流式返回答案，初始化和排队也受超时与心跳保护。"""
    async def run():
        async with _session_guard(req.thread_id), _gate():
            graph = await _get_multiagent()
            kwargs = {"thread_id": req.thread_id, "graph": graph}
            if req.history is not None:
                kwargs["history"] = req.history
            upstream = stream_answer(req.request, **kwargs)
            try:
                async for event in upstream:
                    yield event
            finally:
                await upstream.aclose()
                schedule_prune(req.thread_id)

    async def gen():
        deadline = asyncio.get_running_loop().time() + settings.answer_deadline_seconds
        events = _with_heartbeat(run(), _SSE_HEARTBEAT_SECONDS, deadline=deadline)
        try:
            async for event in events:
                if await request.is_disconnected():
                    break
                yield _sse(event) if isinstance(event, dict) else event
        except TimeoutError:
            yield _sse({"error": "回答超时，已中止本轮"})
        except HTTPException as exc:
            yield _sse({"error": str(exc.detail)})
        except Exception:
            logger.exception("回答流异常")
            yield _sse({"error": "回答服务暂时不可用，请重试"})
        finally:
            await events.aclose()

    return StreamingResponse(gen(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "X-Accel-Buffering": "no",
    })


@router.delete("/threads/{thread_id}")
async def delete_session(thread_id: str):
    """删除会话检查点，与同会话回答互斥。"""
    async with asyncio.timeout(settings.answer_deadline_seconds):
        async with _session_guard(thread_id):
            if not await delete_thread(thread_id):
                raise HTTPException(status_code=503, detail="会话删除失败，请重试")
    return {"ok": True, "thread_id": thread_id}


@router.post("/threads/exists")
async def threads_exist(req: ThreadsExistRequest):
    """批量查询会话检查点是否存在。"""
    values = await asyncio.gather(*(thread_exists(t) for t in req.thread_ids))
    return {"exists": dict(zip(req.thread_ids, values))}
