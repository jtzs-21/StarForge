"""历法工具（LangChain @tool 定义）：当日阳历/农历、节气、值日星宿。

数据获取与字段裁剪在 almanac.py，这里是 agent 可调用的工具层。
"""

from datetime import date

from langchain_core.tools import tool

from starforge.sources.almanac import fetch_day_info, format_day_info
from starforge.core.cache import cache_get, cache_set
from starforge.tools.contract import tool_failure


@tool
def get_date_info() -> str:
    """获取今天的阳历与农历日期、星期、生肖、节气、值日星宿（二十八宿之一）。需要联网。"""
    # 缓存键带日期：跨过零点自然失效，不会把昨天的农历喂给今天
    key = f"dayinfo:{date.today():%Y-%m-%d}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = format_day_info(fetch_day_info())
    except Exception as exc:
        return tool_failure("历法信息获取", exc, "不要编造今天的日期，请如实说明取不到。")
    cache_set(key, text, ttl=86400)
    return text
