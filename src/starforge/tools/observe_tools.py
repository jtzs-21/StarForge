"""观测规划与今晚目标推荐工具。"""

from datetime import datetime

from langchain_core.tools import tool

from starforge.sources.astronomy import plan_observation
from starforge.sources.tonight import format_tonight, recommend
from starforge.core.cache import cache_get, cache_set
from starforge.tools.contract import tool_failure


@tool
def observe_sky(target: str, location: str = "北京") -> str:
    """按当前时刻计算指定天体的观测窗口与方位，卫星结果不复用历史文案。"""
    try:
        text = plan_observation(target, location)
        return f"计算时刻：{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}\n{text}"
    except Exception as exc:
        return tool_failure("观测规划", exc, "请确认天体名和地点是否正确。")


@tool
def suggest_tonight(location: str = "北京", limit: int = 6) -> str:
    """按高度、亮度和月光推荐今晚的 1 至 12 个目标，计算结果缓存一分钟。"""
    limit = max(1, min(int(limit), 12))
    key = f"tonight:v2:{location}:{limit}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = format_tonight(location, recommend(location, limit))
        text = f"计算时刻：{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}\n{text}"
        cache_set(key, text, ttl=60)
        return text
    except Exception as exc:
        return tool_failure("今晚推荐", exc, "请确认地点是否正确，或换一个预置城市。")
