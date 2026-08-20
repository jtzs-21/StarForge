from fastapi import FastAPI
from pydantic import BaseModel

from starforge.multiagent import build_multiagent

app = FastAPI(title="StarForge API", description="太空研究 Agent 平台")
multiagent = build_multiagent()


class ResearchRequest(BaseModel):
    request: str


@app.post("/research")
def research(req: ResearchRequest):
    """提交一个研究请求，返回 Agent 的路由和回答。"""
    result = multiagent.invoke(
        {"request": req.request, "retry_count": 0},
        config={"configurable": {"thread_id": "api-1"}},
    )
    return {"route": result["next"], "answer": result["answer"]}


@app.get("/health")
def health():
    return {"status": "ok", "service": "starforge"}
