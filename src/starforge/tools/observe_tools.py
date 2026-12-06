"""观星工具（LangChain @tool 定义）：观测计划生成。"""

from langchain_core.tools import tool

from starforge.sources.astronomy import plan_resolved_observation
from starforge.sources.sky_resolver import resolve
from starforge.sources.tonight import format_tonight, recommend
from starforge.core.cache import cache_get, cache_set
from starforge.tools.contract import tool_failure


@tool
def observe_sky(target: str, location: str = "北京") -> str:
    """生成观星观测计划：给定天体名（如木星/天狼星/M42）和地点（如上海），返回最佳观测时间和方位。结果缓存 1 小时。"""
    try:
        resolved = resolve(target)
    except Exception as exc:
        cached = cache_get(f"obs:{target}:{location}")
        if cached is not None:
            return cached
        return tool_failure("观测规划", exc, "请确认天体名和地点是否正确。")

    key = f"obs:{resolved.canonical}:{location}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = plan_resolved_observation(resolved, location, requested_name=target)
        cache_set(key, text, ttl=3600)
        return text
    except Exception as exc:
        return tool_failure("观测规划", exc, "请确认天体名和地点是否正确。")


@tool
def suggest_tonight(location: str = "北京", limit: int = 6) -> str:
    """推荐今晚适合观测的天体：按高度角、亮度、月光干扰排序，返回各自的最佳时间、方位与星等。结果缓存 30 分钟。"""
    key = f"tonight:{location}:{limit}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = format_tonight(location, recommend(location, limit))
        cache_set(key, text, ttl=1800)
        return text
    except Exception as exc:
        return tool_failure("今晚推荐", exc, "请确认地点是否正确，或换一个预置城市。")
