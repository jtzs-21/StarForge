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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动自检：核心密钥缺失直接报错（uvicorn 启动失败并给出指引），可选能力缺失打印 warning。"""
    for warning in settings.validate_web():
        logger.warning("[config] %s", warning)
    from starforge.sources.memory import COLLECTION
    logger.info("[启动] StarForge API 就绪，记忆集合 %s", COLLECTION)
    yield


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
    """给静态资源加上显式的 Cache-Control。

    **Starlette 的 StaticFiles 从不设置这个头**（星 1.6 的 file_response 只构造
    FileResponse，一行 cache 相关的代码都没有）。原先这里的注释写着"带 hash 的
    文件名，可长缓存"—— 那句话与事实相反：没有这个头，浏览器只能走启发式新鲜度
    （约 Last-Modified 至今的 10%），而 `emptyOutDir: true` 让每次构建后所有产物的
    mtime 都是几秒前，于是新鲜度≈0，**每次加载每个资源都要回来重新验证一遍**。

    两处的 max-age 不同，理由是文件名会不会变：
    · /assets —— Vite 产物，文件名带内容 hash，改一次名字就变一次。
      所以 immutable 是安全的（不会把用户卡在旧版本上），给一年。
    · /fonts  —— 字体，文件名**不带** hash（hanken-grotesk-400.woff2 就是它）。
      给一年的话换了字重就永远生效不了，所以只给一天：够省掉重复往返，
      又不至于让改动长期卡住。
    （根路径的 index.html 也不带 hash，它在 index() 里单独设了 no-store。）
    """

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
    """站点图标。

    mount("/assets") 只覆盖 /assets 下的文件，而 favicon 在 dist 根目录，
    所以需要单独一条路由——否则浏览器自动请求它拿到 404，标签页显示空白图标。
    """
    f = WEB_DIST / "favicon.svg"
    if not f.exists():
        return Response(status_code=404)
    return FileResponse(f, media_type="image/svg+xml")


@app.get("/health")
def health():
    return {"status": "ok", "service": "starforge"}


@app.get("/", include_in_schema=False)
def index():
    """前端页面（web/ 的 Vue 构建产物，FastAPI 与 API 同源提供）。

    api_token 开启时替换页面 <meta> 里的占位，前端 fetch 据此带 Authorization。
    注意：token 会出现在页面源码里——对"防外部直接打 API"够用；面向公网生产应改用会话/OAuth，
    不应把长效密钥直接交给浏览器（这里仅是本地/演示的务实做法）。
    """
    page = WEB_DIST / "index.html"
    if not page.exists():
        return HTMLResponse(
            "<h1>前端尚未构建</h1>"
            "<p>请在 <code>web/</code> 目录执行：<code>npm install && npm run build</code></p>",
            status_code=503,
        )
    html = page.read_text(encoding="utf-8").replace("__API_TOKEN__", settings.api_token)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
