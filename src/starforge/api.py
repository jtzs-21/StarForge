from fastapi import FastAPI

from starforge.routers import ask, memory

app = FastAPI(title="StarForge API")

app.include_router(ask.router)
app.include_router(memory.router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "starforge"}
