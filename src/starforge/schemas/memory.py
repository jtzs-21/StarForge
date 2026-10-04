from pydantic import BaseModel, Field


class MemoryCountResponse(BaseModel):
    """记忆库记录数。"""

    memory_count: int
    error: str | None = None


class MemorySearchRequest(BaseModel):
    """按语义检索长期记忆。"""

    query: str = Field(..., description="检索词")
    limit: int = Field(3, ge=1, le=10, description="返回条数")


class MemorySearchResponse(BaseModel):
    """记忆检索结果。"""

    hits: list[dict]
    error: str | None = None


class MemoryDeleteResponse(BaseModel):
    """按主题删除记忆的结果。"""

    topic: str
    deleted: int
    error: str | None = None


class MemoryProfileResponse(BaseModel):
    """用户画像查询结果。"""

    profiles: list[dict]
    error: str | None = None


class MemoryProfileDeleteResponse(BaseModel):
    """按 key 删除用户画像的结果。

    字段是 `key` 而不是 `topic` —— 不复用 `MemoryDeleteResponse`：那是主题维度，
    混用会让 response_model 与实际载荷对不上。
    """

    key: str
    deleted: int
    error: str | None = None


class MemoryListResponse(BaseModel):
    """列出数据库所有数据"""
    memories: list[dict]
    total: int
    error: str | None = None


class MemoryTopicsResponse(BaseModel):
    """记忆主题列表（供下拉框）。"""

    topics: list[dict]
    total: int
    error: str | None = None


class MemoryTopicDetailResponse(BaseModel):
    """指定主题的记忆明细 + 该主题的来源。

    来源是**主题级**的一份（不再是每条记忆各挂一份，那会产生 81.6% 的重复）。

    三个字段都**必须有默认值**：下面 except 分支用
    `MemoryTopicDetailResponse(topic=..., memories=[], total=0, error=...)` 构造降级响应，
    写成必填会让本该优雅返回空列表的路径抛 ValidationError 变成 500。
    """

    topic: str
    memories: list[dict]
    total: int
    sources: list[str] = Field(default_factory=list)
    sources_updated_at: float = 0.0
    sources_stale: bool = False
    error: str | None = None
