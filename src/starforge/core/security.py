"""API 鉴权：Bearer Token（`API_TOKEN` 为空时不校验，本地开发即默认状态）。"""

import logging
import secrets

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from starforge.config import settings

logger = logging.getLogger("starforge")

_bearer = HTTPBearer(auto_error=False, description="服务端 `.env` 里配置的 `API_TOKEN`")


async def require_token(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    """校验 `Authorization: Bearer <token>`；未配置 token 时直接放行。"""
    if not settings.api_token:
        return
    # 用 compare_digest 而不是 ==：逐字节比较不泄露前缀匹配长度。
    if creds is not None and secrets.compare_digest(creds.credentials, settings.api_token):
        return
    logger.warning("[auth] 拒绝未授权请求: %s %s", request.method, request.url.path)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="未授权：请在请求头携带 Authorization: Bearer <token>",
        headers={"WWW-Authenticate": "Bearer"},
    )
