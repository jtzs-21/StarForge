from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=50000)


class AskRequest(BaseModel):
    request: str = Field(..., min_length=1, max_length=20000, description="用户问题")
    thread_id: str = Field("web", min_length=1, max_length=128, description="会话 id")
    history: list[HistoryMessage] | None = Field(None, max_length=50)

    @field_validator("request")
    @classmethod
    def non_blank_request(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空白")
        return value

    @model_validator(mode="after")
    def history_budget(self):
        if self.history and sum(len(m.content) for m in self.history) > 200000:
            raise ValueError("历史消息总长度超过上限")
        return self


class AskResponse(BaseModel):
    route: str = Field(..., description="总指挥路由到的专家")
    answer: str = Field(..., description="回答")
    memory_hits: int = Field(0, description="命中的历史记忆条数")


class ThreadsExistRequest(BaseModel):
    """批量问"这些会话在后端还有上下文吗"。"""

    thread_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(..., max_length=100, description="要查询的会话 id 列表")
