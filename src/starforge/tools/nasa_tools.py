"""NASA 数据工具（LangChain @tool 定义）：每日天文图 + 近地天体。"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

from starforge.core.cache import cache_get, cache_set
from starforge.sources.nasa import apod, neo_browse, neo_feed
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
def nasa_neo(limit: int = 5, start_date: str = "", end_date: str = "") -> str:
    """按 UTC 日期查询接近事件，默认 UTC 今天，最多七天；危险分类不等于撞击风险。"""
    limit = max(1, min(int(limit), 20))
    start = start_date or datetime.now(timezone.utc).date().isoformat()
    end = end_date or start
    key = f"nasa:neo:feed:v2:{start}:{end}:{limit}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = neo_feed(start, end, limit)
    except Exception as exc:
        return tool_failure("NASA 近地天体获取", exc, "请稍后重试或改用搜索，不要把目录数据当成今天的接近事件。")
    cache_set(key, text, ttl=900)
    return text
