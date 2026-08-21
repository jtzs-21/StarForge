from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    request: str = Field(..., description="用户问题")


class AskResponse(BaseModel):
    route: str = Field(..., description="总指挥路由到的专家")
    answer: str = Field(..., description="回答")
    memory_hits: int = Field(0, description="命中的历史记忆条数")
