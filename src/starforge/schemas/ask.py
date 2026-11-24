from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    request: str = Field(..., description="用户问题")
    thread_id: str = Field("web", description="会话 id（同 id 挂接历史上下文，换 id 开新会话）")


class AskResponse(BaseModel):
    route: str = Field(..., description="总指挥路由到的专家")
    answer: str = Field(..., description="回答")
    memory_hits: int = Field(0, description="命中的历史记忆条数")


class ThreadsExistRequest(BaseModel):
    """批量问"这些会话在后端还有上下文吗"。"""

    thread_ids: list[str] = Field(..., max_length=100, description="要查询的会话 id 列表")


class ToolResultEvent(BaseModel):
    """一帧 `tool_result`：某个工具跑完了。"""

    # extra=allow 是保命的：前端类型没写全的字段（以后加的）必须原样透传，不能被模型吃掉。
    model_config = ConfigDict(extra="allow")

    name: str = Field(..., description="工具名")
    label: str = Field(..., description="给人看的中文名")
    ok: bool = Field(..., description="是否执行成功")
    summary: str = Field(..., description="一句话结果")


class UsageEvent(BaseModel):
    """一帧 `usage`：这次模型调用花了多少。"""

    model_config = ConfigDict(extra="allow")

    input: int = Field(..., description="输入 token")
    output: int = Field(..., description="输出 token")
    gen_ms: int = Field(..., description="模型耗时（毫秒）")


class AskEvent(BaseModel):
    """流式回答的一条事件，即 SSE 里 `data:` 后那行 JSON。"""

    # 同上：多出来的字段照发，别为了"契约干净"把前端要用的东西过滤掉。
    model_config = ConfigDict(extra="allow")

    status: str | None = Field(None, description="过程状态提示")
    delta: str | None = Field(None, description="正文增量（不是全量）")
    thinking: str | None = Field(None, description="思考增量（只在前端临时显示）")
    reset: str | None = Field(None, description="作废已显示的正文，重来")
    notice: str | None = Field(None, description="附注")
    error: str | None = Field(None, description="本轮错误；前端收到即停止")
    answer: str | None = Field(None, description="最终回答（随 done 帧发出）")
    request_id: str | None = Field(None, description="本轮请求 id")
    title: str | None = Field(None, description="首次回答生成的会话标题")
    title_source: str | None = Field(None, description="生成该标题的原始问题")
    done: bool | None = Field(None, description="本轮正常结束的标记")
    tool_time: float | None = Field(None, description="工具耗时（毫秒）")
    tool_result: ToolResultEvent | None = Field(None, description="工具执行结果")
    usage: UsageEvent | None = Field(None, description="模型用量")
