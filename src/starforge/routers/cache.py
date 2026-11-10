"""受 API 鉴权保护的缓存诊断。"""
from fastapi import APIRouter, Depends, Response

from starforge.core.cache import diagnostics
from starforge.core.security import require_token

router = APIRouter(prefix="/api/cache", tags=["cache"], dependencies=[Depends(require_token)])


@router.get("/stats")
def stats(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return diagnostics()
