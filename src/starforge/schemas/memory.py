from pydantic import BaseModel, Field


class MemoryCountResponse(BaseModel):
    """记忆库记录数。"""

    memory_count: int
    error: str | None = None


class MemoryHit(BaseModel):
    """一条检索命中。"""

    topic: str = ""
    text: str = ""
    sources: list[str] = []
    semantic_score: float | None = None


class MemorySearchRequest(BaseModel):
    """按语义检索长期记忆。"""

    query: str = Field(..., description="检索词")
    limit: int = Field(8, ge=1, le=50, description="返回条数")
    # 记忆库弹层的搜索要「找得到」而不是「只给高分」：超期记忆照样列出，
    # 阈值也比问答链路的 0.75 宽松。问答链路自己调 search_research，不受这里影响。
    include_old: bool = Field(True, description="是否包含超过衰减期的记忆")
    min_score: float = Field(0.3, ge=0.0, le=1.0, description="最低语义得分")


class MemorySearchResponse(BaseModel):
    """记忆检索结果。"""

    hits: list[MemoryHit] = []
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
    """按 key 删除用户画像的结果。"""

    key: str
    deleted: int
    error: str | None = None


class MemoryListResponse(BaseModel):
    """列出数据库所有数据。"""
    memories: list[dict]
    total: int
    error: str | None = None


class MemoryTopicsResponse(BaseModel):
    """记忆主题列表（供下拉框）。"""

    topics: list[dict]
    total: int
    error: str | None = None


class MemoryTopicDetailResponse(BaseModel):
    """指定主题的记忆明细 + 该主题的来源。"""

    topic: str
    memories: list[dict]
    total: int
    sources: list[str] = Field(default_factory=list)
    sources_updated_at: float = 0.0
    sources_stale: bool = False
    error: str | None = None
