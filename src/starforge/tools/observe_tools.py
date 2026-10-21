"""观星工具（LangChain @tool 定义）：观测计划生成。"""

from langchain_core.tools import tool

from starforge.sources.astronomy import plan_observation
from starforge.sources.sky_resolver import resolve
from starforge.core.cache import cache_get, cache_set
from starforge.tools.contract import tool_failure


@tool
def observe_sky(target: str, location: str = "北京") -> str:
    """生成观星观测计划：给定天体名（如木星/天狼星/M42）和地点（如上海），返回最佳观测时间和方位。结果缓存 1 小时。"""
    try:
        key = f"obs:{resolve(target).canonical}:{location}"
    except Exception:
        key = f"obs:{target}:{location}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = plan_observation(target, location)
        cache_set(key, text, ttl=3600)
        return text
    except Exception as exc:
        return tool_failure("观测规划", exc, "请确认天体名和地点是否正确。")
