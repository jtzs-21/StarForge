"""NASA 数据工具（LangChain @tool 定义）：每日天文图 + 近地天体。"""

from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

from starforge.core.cache import cache_get, cache_set
from starforge.sources.nasa import apod, neo_browse
from starforge.tools.contract import tool_failure


@tool
def nasa_apod(date: str = "") -> str:
    """获取 NASA APOD 的图片或视频、说明和来源，按业务日期缓存 24 小时。"""
    resolved_date = date or datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    key = f"nasa:apod:v4:{resolved_date}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = apod(resolved_date)
    except Exception as exc:
        return tool_failure("NASA APOD 获取", exc,
                            "本次未取得可核实的 APOD，不要把站点模板或占位图当作该日期内容。可稍后重试或改用搜索。")
    cache_set(key, text, ttl=86400)
    return text


@tool
def nasa_neo(limit: int = 5) -> str:
    """获取近地天体（小行星）的结构化数据：名称、直径、是否危险。结果缓存 24 小时。"""
    limit = max(1, min(int(limit), 20))
    key = f"nasa:neo:{limit}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = neo_browse(limit)
    except Exception as exc:
        return tool_failure("NASA 近地天体获取", exc, "请稍后重试或改用搜索。")
    cache_set(key, text, ttl=86400)
    return text
