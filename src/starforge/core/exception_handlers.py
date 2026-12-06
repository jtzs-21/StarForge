"""FastAPI 全局异常处理器 — 统一错误响应格式。"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeoutError
from starforge.core.errors import CheckpointOutcomeUnknown, CheckpointUnavailable, is_storage_unavailable

logger = logging.getLogger("starforge")


def register_exception_handlers(app: FastAPI) -> None:
    """注册全局异常处理器，统一错误响应格式 {success, code, message, detail}。"""

    async def storage_unavailable(request: Request, exc: Exception):
        return JSONResponse(status_code=503, headers={"Retry-After": "5"}, content={
            "success": False, "code": 503,
            "message": "会话存储暂不可用，请稍后重试", "detail": None,
        })

    for kind in (CheckpointUnavailable, RedisConnectionError, RedisTimeoutError):
        app.add_exception_handler(kind, storage_unavailable)

    @app.exception_handler(CheckpointOutcomeUnknown)
    async def checkpoint_outcome_unknown(request: Request, exc: CheckpointOutcomeUnknown):
        return JSONResponse(status_code=503, content={
            "success": False, "code": 503, "message": str(exc),
            "detail": {"outcome": "unknown", "request_id": exc.request_id},
        })

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        """处理 HTTP 异常（HTTPException、404 等）。"""
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "code": exc.status_code,
                "message": str(exc.detail),
                "detail": None,
            },
            # 别把 headers 丢了：401 的 WWW-Authenticate、429 的 Retry-After 都靠它。
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        """处理请求参数校验失败（422），把字段错误展开成可读信息。"""
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "code": 422,
                "message": "请求参数校验失败",
                "detail": exc.errors(),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        """兜底：所有未捕获异常。记录日志，绝不把原始错误细节泄露给前端。"""
        if is_storage_unavailable(exc):
            return await storage_unavailable(request, exc)
        logger.exception("未处理的异常: %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "code": 500,
                "message": "服务器内部错误",
                "detail": None,
            },
        )
