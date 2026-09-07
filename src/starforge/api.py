from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from starforge.exception_handlers import register_exception_handlers
from starforge.routers import ask, memory

app = FastAPI(title="StarForge API")

register_exception_handlers(app)
app.include_router(ask.router)
app.include_router(memory.router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "starforge"}


@app.get("/", include_in_schema=False)
def index():
    """流式聊天前端页面（FastAPI 与 API 同源，供浏览器访问）。"""
    return FileResponse(Path(__file__).parent / "web" / "index.html")
