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

# 前端是 web/ 下的 Vue 工程，构建产物在 web/dist（`npm run build`）。
# 每次请求读磁盘（而非启动时缓存），改完重新构建即时生效、不用重启后端。
WEB_DIST = Path(__file__).parent.parent.parent / "web" / "dist"

logger = logging.getLogger("starforge")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动自检：核心密钥缺失直接报错（uvicorn 启动失败并给出指引），可选能力缺失打印 warning。"""
    for warning in settings.validate_web():
        logger.warning("[config] %s", warning)
    # **无条件打一行启动日志**。原先配置齐全时启动一条日志都没有，只有 uvicorn
    # 自己的 `INFO: Application startup complete.` —— 那行是 uvicorn 打的，跟我们的
    # 日志系统无关。于是"应用日志根本没配上"与"应用起来了但没话说"看起来一模一样。
    # 2026-09-12 排查"启动怎么看不到日志"时，就是因为少了这一行而要一路查到进程列表。
    # 局部导入：本模块的 `memory` 是 routers.memory（路由），不是记忆层，名字会撞。
    from starforge.sources.memory import COLLECTION
    logger.info("[启动] StarForge API 就绪，记忆集合 %s", COLLECTION)
    yield


app = FastAPI(title="StarForge API", lifespan=lifespan)

# 中间件顺序：CORS 必须最外层，鉴权在内。
#
# **add_middleware 是前插**：最后 add 的在最外层（与"按调用顺序从外到内"的直觉相反），
# 所以这里先加鉴权、后加 CORS，CORS 才在最外层。顺序不是风格问题：
# 鉴权若在 CORS 外层，它自己返回的 401 会**短路**掉 CORS 中间件，
# 跨域浏览器拿不到 Access-Control-Allow-Origin，只看到笼统的 "Failed to fetch"，
# 读不到 401 状态码和"未授权"说明。测试见 tests/test_api_middleware.py。
_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(BearerAuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,  # allow_origins="*" 时必须 False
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


# Vite 产物的静态资源。目录不存在时跳过，让 GET / 给出"尚未构建"的明确提示，
# 而不是启动就报错。
if (WEB_DIST / "assets").exists():
    app.mount("/assets", _CachedStatic(
        directory=WEB_DIST / "assets",
        max_age="public, max-age=31536000, immutable",
    ), name="assets")

# 自托管字体。main.css 的 @font-face 指向 /fonts/*，文件名不带 hash。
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
        # 明确告诉怎么修，比抛 500 好排查
        return HTMLResponse(
            "<h1>前端尚未构建</h1>"
            "<p>请在 <code>web/</code> 目录执行：<code>npm install && npm run build</code></p>",
            status_code=503,
        )
    html = page.read_text(encoding="utf-8").replace("__API_TOKEN__", settings.api_token)
    # no-store：页面动态注入 token，禁止缓存，否则改了 token 浏览器还用旧的
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
