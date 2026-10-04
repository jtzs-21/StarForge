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
    """进程级并发闸：同时在跑的回答轮数上界（见 config 的 `max_concurrent_asks`）。

    超出的请求在这里排队等待，**不是被拒**。单用户下永远撞不到；它的意义是被脚本
    扫或多人同时用时有个封顶 —— 没有它的话每个进来的请求都会立刻去打模型和搜索。

    懒建而不是模块级常量：`asyncio.Semaphore` 要绑在运行中的事件循环上，而本模块
    在 import 期还没有循环（图本身也是同样的理由才懒加载的）。
    """
    global _ask_gate
    if _ask_gate is None:
        _ask_gate = asyncio.Semaphore(settings.max_concurrent_asks)
    return _ask_gate


def _sse(obj: dict) -> bytes:
    """把一条事件编码成 SSE 线格式。

    **用 FastAPI 内建的 `format_sse_event`**（0.135+）而不是手写字符串拼接：
    它负责 `data:` 前缀、多行拆分与结尾空行这些规范细节。
    产出与前端解析（`api.ts` 的 `line.slice(5)` + `JSON.parse`）逐字兼容。
    """
    return format_sse_event(data_str=json.dumps(obj, ensure_ascii=False))


# SSE 注释帧（以 `:` 开头）：客户端按规范必须忽略它，只用来证明"这条连接还活着"。
# 直接用内建的 `KEEPALIVE_COMMENT`。
#
# ⚠️ **曾经是个 bug**：它原先是个裸字符串 `": ping\n\n"`，而 `gen()` 对它也调 `_sse()`，
# 于是实际发出去的是 `data: ": ping\n\n"` —— 前端 `JSON.parse` 出来是个**字符串**
# （合法 JSON！），当成帧用了，注释语义完全没生效。
# 现在的 `gen()` 对心跳**原样透传**、不套 `_sse`（见那里的 isinstance 判断）。
_SSE_HEARTBEAT = KEEPALIVE_COMMENT

# 心跳间隔（秒）。15 是照着最常见的网关空闲超时定的：nginx 的 `proxy_read_timeout`
# 默认 60s，四倍余量足够，又不会把连接刷得太吵。
_SSE_HEARTBEAT_SECONDS = 15.0


async def _with_heartbeat(agen, every: float):
    """在事件之间的空档里补发心跳，让 SSE 连接不至于被判空闲而掐断。

    为什么需要：两次事件之间可能静默很久 —— 模型在思考、并行分支在等，还有（加了整轮
    墙钟上界之后）一轮卡死的回答最长会静默到超时为止。中间若有 nginx/网关，空闲连接
    会被**掐断**，用户看到的是"回答突然没了"，而且**拿不到我们那条超时提示**。

    写法上有个坑：**超时时不能去取消 `__anext__()`**。取消会把 CancelledError 抛进
    生成器体内，直接把 `stream_answer` 打死 —— 它还等着被继续消费。所以这里用
    `asyncio.wait` 等**同一个已经建好的 task**：超时就发个心跳，然后接着等它，
    一个字都不打断上游。
    """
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
        # 收尾时**可能**还有一次 `__anext__` 挂在飞：挂在心跳帧上被关闭时，或者这道
        # 包装层在 `asyncio.wait` 上被超时取消时。（注意：在事件帧上被 break 掉时
        # `pending` 已经是 None —— 别按那个直觉理解这段。）
        #
        # **顺序不能反**：`aclose()` 撞上正在运行的 `__anext__` 会抛
        # "asynchronous generator is already running"。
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
                # 按轮字段的重置交给图里的 begin_turn 节点（一处集中，入口不用各记一遍）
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
        # 非流式没有"已流出的半截"可言，直接给 504 比 200 带半截答案干净
        logger.warning("[ask] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
        raise HTTPException(status_code=504, detail="回答超时，已中止本轮") from None
    finally:
        # 每轮结束后在**后台**压一次检查点（见 multiagent.schedule_prune）。
        # 放 finally 而不是成功路径：超时/报错也该压，而且它不阻塞任何响应。
        schedule_prune(req.thread_id)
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

    两种中止：客户端断开（on_disconnect=cancel）、单轮超过 `answer_deadline_seconds`。
    后者补一条 error 事件收尾，已流出的正文保留 —— 两者都见 gen() 里的说明。
    """
    async def gen():
        # **必须复用 `_get_multiagent()` 的进程级单例**。原先这里不传 `graph`，
        # `stream_answer` 内部就走 `graph or await build_multiagent()` —— 于是**每一条
        # 流式消息都重建整张图**（含 `create_supervisor` 内部的 `create_react_agent`）。
        # 实测每次约 0.25s，且每条消息打印一次 LangGraph v1 弃用警告。
        #
        # 官方明确这是反模式：`compile()` 是**每个图实例一次**的操作，编译产物
        # 跨请求可复用（"Never recompile the same graph repeatedly in a loop or
        # request handler"；langchain 官方项目 deepagents 有同款修复 commit）。
        # 而且 `multiagent._build_graph()` 每次会**重新赋值模块级 `_team_graph`** ——
        # 重建即等于把正在飞行中的那一轮的总指挥换掉。
        graph = await _get_multiagent()
        evs = _with_heartbeat(
            stream_answer(req.request, thread_id=req.thread_id, graph=graph),
            _SSE_HEARTBEAT_SECONDS,
        )
        try:
            # `_gate()` 先于 `asyncio.timeout` —— 排队等并发闸的时间不该算进这一轮的
            # 墙钟预算里，用户等的是"开始跑之后多久"，不是"从提交到出结果"。
            #
            # `asyncio.timeout` 挡的是**整轮总时长**：`llm_timeout_read` 只管块与块的
            # 间隔，一个"每 60 秒吐一个字"的流永远不会触发它；而一轮复合请求串起
            # 总指挥 → 专家 → 合成 → 评审，每段各自都在预算内，加起来没有上界。
            async with _gate(), asyncio.timeout(settings.answer_deadline_seconds):
                async for ev in evs:
                    # **每个事件后查一次客户端还在不在**（deer-flow 的做法：轮询
                    # `request.is_disconnected()` 而不是等 task 抛异常）。
                    # 用户关掉页面/刷新时，agent 不该继续把这一轮跑完 —— 一次研究要
                    # 联网十几秒、烧掉真实的搜索与模型额度，而没人会看到结果。
                    # 断开即中断：跳出循环会让 stream_answer 的异步生成器被关闭，
                    # 从而把取消传播进 graph.astream（本轮就此停下）。
                    if await request.is_disconnected():
                        logger.info("[stream] 客户端断开，中断本轮（on_disconnect=cancel）")
                        break
                    # stream_answer 产出的是结构化事件 dict；心跳是**已经编码好的
                    # SSE 注释帧**（bytes），对它再套一次 `_sse` 会把 `: ping` 包成
                    # `data: ": ping"` —— 那正是之前心跳失效的原因。所以按类型分流。
                    yield _sse(ev) if isinstance(ev, dict) else ev
        except TimeoutError:
            # 流已经开了，HTTP 状态码改不了 —— 补一条事件让前端把这一轮收尾。
            # 已经流出去的正文保留：半份研究比空屏有用。
            logger.warning("[stream] 超出每轮墙钟上界 %ss，中止", settings.answer_deadline_seconds)
            yield _sse({"error": "回答超时，已中止本轮"})
        except Exception as exc:
            yield _sse({"error": str(exc)})
        finally:
            # 每轮结束后在**后台**压一次检查点。放 finally：客户端中途断开、超时中止，
            # 这一轮该写的检查点也已经写了，同样值得压。
            schedule_prune(req.thread_id)
            # **显式关上游**，不靠 GC。包装层的收尾里有 `await`，而 GC 触发的 close
            # 是异步跑完的 —— 既不确定及时，也不会把取消送进 graph.astream。
            await evs.aclose()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        # 响应头照 deer-flow：Cache-Control 防中间层缓存；X-Accel-Buffering 关掉
        # nginx 的响应缓冲 —— 不关的话 SSE 会被攒成一批才发，流式就没了。
        # 补 `no-store, must-revalidate` 跟 SuperMew 对齐：`no-cache` 只说"每次都要
        # 回源验证"，仍允许存；这条回答是逐次生成的，**一份都不该落盘**。
        # （没有照抄它的 `Connection: keep-alive` —— 那是逐跳头，由 ASGI 服务器管。）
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
    """批量问"这些会话在后端还有上下文吗"。

    会话列表只存在浏览器 localStorage，而检查点会因 TTL 到期（默认 30 天没用过）
    整批消失 —— 那时前端界面上历史看着都在、agent 却失忆。前端拿这份结果标出
    "上下文已过期"，免得用户白问一句才发现。

    单个 id 查不出来时按"存在"返回（宁可少提示，也不要误报过期）。
    """
    return {"exists": {t: await thread_exists(t) for t in req.thread_ids}}

