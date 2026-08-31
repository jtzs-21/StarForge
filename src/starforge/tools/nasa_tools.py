"""NASA 数据工具（LangChain @tool 定义）：每日天文图 + 近地天体。

数据获取在 nasa.py，这里是 agent 可调用的工具层。
"""

from langchain_core.tools import tool

from starforge.cache import cache_get, cache_set
from starforge.nasa import apod, neo_browse


@tool
def nasa_apod(date: str = "") -> str:
    """获取 NASA 每日天文图片（APOD）的标题、说明和链接。结果缓存 24 小时。"""
    key = f"nasa:apod:{date}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    text = apod(date)
    cache_set(key, text, ttl=86400)
    return text


@tool
def nasa_neo(limit: int = 5) -> str:
    """获取近地天体（小行星）的结构化数据：名称、直径、是否危险。结果缓存 24 小时。"""
    key = f"nasa:neo:{limit}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    text = neo_browse(limit)
    cache_set(key, text, ttl=86400)
    return text
