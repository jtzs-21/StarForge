import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from starforge.config import settings
from starforge.core.exception_handlers import register_exception_handlers
from starforge.routers import ask, cache, memory

WEB_DIST = Path(__file__).parent.parent.parent / "web" / "dist"

logger = logging.getLogger("starforge")


_warm_task: asyncio.Task | None = None
_jev_warm: asyncio.Task | None = None
_embed_warm: asyncio.Task | None = None


def _warm_apod() -> None:
    """预热 APOD：DNS、TLS 握手与内容缓存一次备好，首个提问直接命中。

    实测这笔冷启动成本很集中：`science.nasa.gov` 首次 DNS 7.5 秒、冷 TLS 握手 1.6 秒，
    而热连接只要 0.07 秒。放在启动后台跑，用户第一次问就不再替我们等这些。
    只读公开数据，失败静默 —— 真正请求时仍有完整兜底与明确报错。
    """
    from starforge.sources.nasa import warm_sources
    from starforge.tools.nasa_tools import nasa_apod

    warm_sources()
    try:
        nasa_apod.invoke({})          # 顺带把结果写进缓存，命中率换成响应速度
    except Exception:
        pass


async def _warm_jev() -> None:
    """预热 JEV：DNS 解析 + TLS 握手。失败静默 —— 真正请求时仍会自己解析与回落。"""
    from starforge.orchestration import jev_router
    try:
        await jev_router.warmup()
    except Exception:
        logger.warning("[启动] JEV 预热失败（不影响请求）", exc_info=True)


def _warm_embed() -> None:
    """预热 embedding：冷启动首次调用实测 2.0 秒，热连接只要 0.14 秒。

    这段在**每个问题**的必经路径上（记忆检索要先向量化），不预热的话第一个问题
    白等两秒。顺带把 lru 填上一条，同句再问直接 0ms。失败静默。
    """
    from starforge.core.cache import _embed, warn_if_eviction_unsafe
    from starforge.sources import retrieval
    try:
        _embed("预热")
    except Exception:
        logger.warning("[启动] embedding 预热失败（不影响请求）", exc_info=True)
    retrieval.warmup()
    # 淘汰策略自检：写缓存失败被吞掉，只会悄悄变慢，所以启动时喊一次。
    try:
        warn_if_eviction_unsafe()
    except Exception:
        logger.warning("[启动] Redis 淘汰策略自检失败（不影响请求）", exc_info=True)


async def close_jev() -> None:
    from starforge.orchestration import jev_router
    await jev_router.close_client()


async def _warm_graph():
    """建图（编译 + AsyncRedisSaver 连接）挪到启动：首个提问不再替我们等这一次。"""
    from starforge.orchestration.multiagent import build_multiagent
    return await build_multiagent()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动自检：核心密钥缺失直接报错（uvicorn 启动失败并给出指引），可选能力缺失打印 warning。"""
    global _warm_task, _jev_warm, _embed_warm
    for warning in settings.validate_web():
        logger.warning("[config] %s", warning)
    # 追踪在起任何请求之前决定，之后不再改动（Client 只该初始化一次）。
    from starforge.middleware.logger import configure_tracing
    configure_tracing()
    from starforge.sources.memory import COLLECTION
    # 进程级单例放 app.state：别再靠模块级全局 + 懒加载（并发首请求会各建一份）。
    app.state.ask_gate = asyncio.Semaphore(settings.max_concurrent_asks)
    app.state.graph_task = asyncio.create_task(_warm_graph())
    _warm_task = asyncio.create_task(asyncio.to_thread(_warm_apod))
    # embedding 的冷启动是秒级的（实测 2.0s → 热连接 0.14s），而每个问题都要先向量化
    _embed_warm = asyncio.create_task(asyncio.to_thread(_warm_embed))
    # JEV 的冷 DNS/冷 TLS 必须挪出首个问题：它的超时只有 4s，而冷解析是秒级的
    _jev_warm = asyncio.create_task(_warm_jev())
    logger.info("[启动] StarForge API 就绪，记忆集合 %s", COLLECTION)
    try:
        yield
    finally:
        try:
            graph_task = getattr(app.state, "graph_task", None)
            if graph_task is not None and not graph_task.done():
                graph_task.cancel()
            if graph_task is not None:
                await asyncio.gather(graph_task, return_exceptions=True)
        except Exception:
            logger.warning("图构建任务取消失败", exc_info=True)
        try:
            if _warm_task is not None and not _warm_task.done():
                _warm_task.cancel()
        except Exception:
            logger.warning("APOD 预热任务取消失败", exc_info=True)
        try:
            if _embed_warm is not None and not _embed_warm.done():
                _embed_warm.cancel()
        except Exception:
            logger.warning("embedding 预热任务取消失败", exc_info=True)
        try:
            if _jev_warm is not None and not _jev_warm.done():
                _jev_warm.cancel()
            await close_jev()
        except Exception:
            logger.warning("JEV 客户端关闭失败", exc_info=True)
        # NASA 的 httpx 连接池必须释放，不能被前面的取消动作挡掉。
        try:
            from starforge.sources.nasa import close_client
            close_client()
        except Exception:
            logger.warning("NASA 客户端关闭失败", exc_info=True)
        # LLM 的连接池也是进程级共用的，退出时一并关掉。
        try:
            from starforge.orchestration.agents import aclose_llm_clients
            await aclose_llm_clients()
        except Exception:
            logger.warning("LLM 客户端关闭失败", exc_info=True)
        # checkpoint 的 Redis 连接池同理：不关就留到进程被回收。
        try:
            from starforge.orchestration.multiagent import close_checkpointer
            await close_checkpointer()
        except Exception:
            logger.warning("checkpoint 连接关闭失败", exc_info=True)
        try:
            from starforge.core.coordination import close_coordination
            from starforge.core.redis_runtime import close_cache
            await close_coordination(app)
            await asyncio.to_thread(close_cache)
        except Exception:
            logger.warning("缓存连接关闭失败", exc_info=True)
        # 追踪队列里的数据要在进程结束前刷出去，否则最后几轮会丢。
        try:
            from starforge.middleware.logger import flush_tracing
            flush_tracing()
        except Exception:
            logger.warning("追踪数据冲刷失败", exc_info=True)


app = FastAPI(title="StarForge API", lifespan=lifespan)

_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)
app.include_router(ask.router)
app.include_router(memory.router)
app.include_router(cache.router)

class _CachedStatic(StaticFiles):
    """给静态资源加上显式的 Cache-Control。"""

    def __init__(self, *args, max_age: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._cache_control = max_age

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = self._cache_control
        return resp


if (WEB_DIST / "assets").exists():
    app.mount("/assets", _CachedStatic(
        directory=WEB_DIST / "assets",
        max_age="public, max-age=31536000, immutable",
    ), name="assets")

if (WEB_DIST / "fonts").exists():
    app.mount("/fonts", _CachedStatic(
        directory=WEB_DIST / "fonts",
        max_age="public, max-age=86400",
    ), name="fonts")


@app.get("/favicon.svg", include_in_schema=False)
def favicon():
    """站点图标。"""
    f = WEB_DIST / "favicon.svg"
    if not f.exists():
        return Response(status_code=404)
    return FileResponse(f, media_type="image/svg+xml")


@app.get("/health")
def health():
    return {"status": "ok", "service": "starforge"}


@app.get("/", include_in_schema=False)
def index():
    """前端页面（web/ 的 Vue 构建产物，FastAPI 与 API 同源提供）。"""
    page = WEB_DIST / "index.html"
    if not page.exists():
        return HTMLResponse(
            "<h1>前端尚未构建</h1>"
            "<p>请在 <code>web/</code> 目录执行：<code>npm install && npm run build</code></p>",
            status_code=503,
        )
    # 不注入 API_TOKEN：首页是公开的，把密钥写进 HTML 等于泄露。前端在 401 时
    # 弹窗让用户填，存 sessionStorage（见 web/src/api.ts 的 authHeaders）。
    html = page.read_text(encoding="utf-8").replace("__API_TOKEN__", "")
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
