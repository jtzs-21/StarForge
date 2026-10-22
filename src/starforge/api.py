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
from starforge.middleware.auth import BearerAuthMiddleware
from starforge.routers import ask, memory

WEB_DIST = Path(__file__).parent.parent.parent / "web" / "dist"

logger = logging.getLogger("starforge")


_warm_task: asyncio.Task | None = None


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动自检：核心密钥缺失直接报错（uvicorn 启动失败并给出指引），可选能力缺失打印 warning。"""
    global _warm_task
    for warning in settings.validate_web():
        logger.warning("[config] %s", warning)
    from starforge.sources.memory import COLLECTION
    from starforge.orchestration.multiagent import prepare_runtime
    prepare_runtime()
    # 持有引用：事件循环不会回收正在跑的任务，但裸 create_task 的结果没人引用，
    # 静态检查与 CPython 文档都要求显式保存，避免被当成可丢弃对象。
    _warm_task = asyncio.create_task(asyncio.to_thread(_warm_apod))
    logger.info("[启动] StarForge API 就绪，记忆集合 %s", COLLECTION)
    try:
        yield
    finally:
        from starforge.orchestration.multiagent import close_background_tasks, close_runtime
        from starforge.sources.nasa import close_client
        try:
            await close_background_tasks()
        finally:
            try:
                await close_runtime()
            finally:
                if _warm_task is not None and not _warm_task.done():
                    _warm_task.cancel()
                ask.reset_runtime()
                close_client()


app = FastAPI(title="StarForge API", lifespan=lifespan)

_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(BearerAuthMiddleware)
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
    html = page.read_text(encoding="utf-8").replace("__API_TOKEN__", "")
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
