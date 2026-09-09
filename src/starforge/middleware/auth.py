"""API 鉴权 — 可选 Bearer Token 校验（Starlette HTTP 中间件）。

- settings.api_token 为空：不启用（本地裸跑，维持原行为）。
- settings.api_token 非空：除 /health 外的所有请求需带 `Authorization: Bearer <token>`，
  否则 401。公网/多端暴露时用，防陌生请求烧你的模型/搜索配额。
"""
import logging

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse

from starforge.config import settings

logger = logging.getLogger("starforge")

# 开放路径：/health 健康检查；/ 是前端页面入口（token 靠它注入，页面本身无敏感数据，数据都在 /api/*）。
_OPEN_PATHS = {"/health", "/"}


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint):
        # 未配置 token = 鉴权关闭，直接放行（不打断本地开发）
        if not settings.api_token or request.url.path in _OPEN_PATHS:
            return await call_next(request)
        auth = request.headers.get("Authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else ""
        if token == settings.api_token:
            return await call_next(request)
        logger.warning("[auth] 拒绝未授权请求: %s %s", request.method, request.url.path)
        return JSONResponse(status_code=401, content={
            "success": False, "code": 401,
            "message": "未授权：请在请求头携带 Authorization: Bearer <token>",
            "detail": None,
        })
