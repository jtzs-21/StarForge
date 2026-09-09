import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from starforge.config import settings
from starforge.auth import create_db_and_tables, register_auth_routes
from starforge.exception_handlers import register_exception_handlers
from starforge.middleware.auth import BearerAuthMiddleware
from starforge.routers import ask, memory

# 前端模板：每次请求读磁盘（而非启动时缓存），改前端文件即时生效、无需重启。
# 启用 API_TOKEN 时把 token 注入 __API_TOKEN__ 占位，前端 fetch 带上它。

logger = logging.getLogger("starforge")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动自检：核心密钥缺失直接报错（uvicorn 启动失败并给出指引），可选能力缺失打印 warning。"""
    for warning in settings.validate_web():
        logger.warning("[config] %s", warning)
    if settings.auth_secret:
        await create_db_and_tables()  # 建 users 表（多用户认证）
        logger.info("多用户认证已启用（用户库: %s）", settings.users_db_path)
    yield


app = FastAPI(title="StarForge API", lifespan=lifespan)

# 中间件顺序：CORS 最外层 → 可选鉴权。
_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,  # allow_origins="*" 时必须 False
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(BearerAuthMiddleware)

register_exception_handlers(app)
app.include_router(ask.router)
app.include_router(memory.router)
register_auth_routes(app)


@app.get("/health")
def health():
    return {"status": "ok", "service": "starforge"}


@app.get("/", include_in_schema=False)
def index():
    """流式聊天前端页面（FastAPI 与 API 同源，供浏览器访问）。

    api_token 开启时注入到页面 <meta>，前端 fetch 据此带 Authorization，页面不被 401 拦。
    注意：token 会出现在页面源码里——对"防外部直接打 API"够用；面向公网生产应改用会话/OAuth，
    不应把长效密钥直接交给浏览器（这里仅是本地/演示的务实做法）。
    """
    html = (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8").replace("__API_TOKEN__", settings.api_token)
    # no-store：页面动态注入 token、且前端文件常改，禁止缓存，否则改样式后浏览器还显示旧版。
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
