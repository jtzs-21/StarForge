from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    request: str = Field(..., description="用户问题")
    thread_id: str = Field("web", description="会话 id（同 id 挂接历史上下文，换 id 开新会话）")


class AskResponse(BaseModel):
    route: str = Field(..., description="总指挥路由到的专家")
    answer: str = Field(..., description="回答")
    memory_hits: int = Field(0, description="命中的历史记忆条数")


class ThreadsExistRequest(BaseModel):
    """批量问"这些会话在后端还有上下文吗"。

    用例：会话列表只存在浏览器 localStorage，而检查点会因 TTL 到期整批消失 ——
    那时前端界面上历史看着都在、agent 却失忆。前端拿这份结果标出"上下文已过期"。
    """

    # 上限 100：每个 id 要查一次 Redis，不设上限的话一个请求就能放大成上万次查询
    thread_ids: list[str] = Field(..., max_length=100, description="要查询的会话 id 列表")
