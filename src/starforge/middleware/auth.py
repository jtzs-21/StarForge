"""API 鉴权 — 可选 Bearer Token 校验（Starlette HTTP 中间件）。"""
import logging
import secrets

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse

from starforge.config import settings

logger = logging.getLogger("starforge")

_OPEN_PATHS = {"/health", "/", "/favicon.svg"}


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint):
        if (not settings.api_token or request.url.path in _OPEN_PATHS
                or request.url.path.startswith(("/assets/", "/fonts/"))):
            return await call_next(request)
        auth = request.headers.get("Authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else ""
        if secrets.compare_digest(token.encode(), settings.api_token.encode()):
            return await call_next(request)
        logger.warning("[auth] 拒绝未授权请求: %s %s", request.method, request.url.path)
        return JSONResponse(status_code=401, content={
            "success": False, "code": 401,
            "message": "未授权：请在请求头携带 Authorization: Bearer <token>",
            "detail": None,
        })
