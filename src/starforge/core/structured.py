"""三处「问模型要 JSON」的结构化输出：schema + 一次调用。"""

import logging

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class GateVerdict(BaseModel):
    """安全门判定。"""

    unsafe: bool = Field(description="整句请求是否触碰红线")
    reason: str = Field(default="", description="一句中文说明，safe 时留空")


class ReviewResult(BaseModel):
    """评审结论（字段名与提示词里的 JSON 键一致：pass / comment）。"""

    passed: bool = Field(default=True, alias="pass", description="是否通过")
    comment: str = Field(default="", description="一句面向用户的中文建议")


class Profile(BaseModel):
    """用户画像的一条。"""

    key: str = Field(description="画像键，如「家乡」")
    value: str = Field(description="画像值，如「武汉」")


class MemoryDecision(BaseModel):
    """记忆沉淀决策。"""

    save_type: str = Field(default="skip", description="skip / new / update")
    topic: str = Field(default="", description="主题名，5-15 字")
    profiles: list[Profile] = Field(default_factory=list, description="可提取到的用户画像")


async def astructured(llm, schema, prompt: str):
    """用 json 模式取一次结构化结果；解析不出来返回 None（调用方自定兜底）。"""
    try:
        return await llm.with_structured_output(schema, method="json_mode").ainvoke(prompt)
    except Exception as exc:
        logger.warning("[structured] %s 失败（%s）: %s", schema.__name__,
                       type(exc).__name__, exc)
        return None
