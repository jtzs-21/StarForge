"""NASA 数据工具（LangChain @tool 定义）：每日天文图 + 近地天体。

数据获取在 nasa.py，这里是 agent 可调用的工具层。
"""

from langchain_core.tools import tool

from starforge.core.cache import cache_get, cache_set
from starforge.sources.nasa import apod, neo_browse
from starforge.tools.contract import tool_failure


@tool
def nasa_apod(date: str = "") -> str:
    """获取 NASA 每日天文图片（APOD）的标题、说明和链接。结果缓存 24 小时。"""
    key = f"nasa:apod:{date}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    # 原先没有 try/except：nasa.py 的 raise_for_status 直接冒到 LangChain，
    # 失败被框架转成它自己版本的错误文本（格式随版本变），证据门控无法可靠识别。
    try:
        text = apod(date)
    except Exception as exc:
        return tool_failure("NASA APOD 获取", exc, "请稍后重试或改用搜索。")
    cache_set(key, text, ttl=86400)
    return text


@tool
def nasa_neo(limit: int = 5) -> str:
    """获取近地天体（小行星）的结构化数据：名称、直径、是否危险。结果缓存 24 小时。"""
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
