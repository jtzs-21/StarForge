from fastapi import FastAPI

from starforge.exception_handlers import register_exception_handlers
from starforge.routers import ask, memory

app = FastAPI(title="StarForge API")

register_exception_handlers(app)
app.include_router(ask.router)
app.include_router(memory.router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "starforge"}
