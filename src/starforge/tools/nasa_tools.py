"""NASA 数据工具（LangChain @tool 定义）：每日天文图 + 近地天体。"""

import re
from datetime import date as Date
from datetime import datetime, time, timedelta, timezone

from langchain_core.tools import tool

from starforge.core.cache import cache_get, cache_set
# `neo_browse` 本文件没直接调用，但 tests/domain/test_nasa.py 靠
# `monkeypatch.setattr(nasa_tools, "neo_browse", ...)` 做锚点，验证
# nasa_neo 用的是 neo_feed 而不是目录浏览 —— 删掉那条测试会塌。
from starforge.sources.nasa import apod, neo_browse, neo_feed
from starforge.tools.contract import tool_failure

_APOD_DATE = re.compile(r"日期：(\d{4}-\d{2}-\d{2})")
# APOD 按美东日期发布，新图在美东 00:00 左右上线，即 UTC 04:00（夏令时）或 05:00（冬令时）。
# 取 04:00 作为失效点：宁可多查一次，也不要在当天已更新后继续给旧图。
_APOD_RELEASE_UTC = time(4, 0)
_MAX_LATEST_TTL = 6 * 3600
_MIN_LATEST_TTL = 300


def _latest_ttl(text: str, *, now: datetime | None = None) -> int:
    """「最新可用」缓存到下一次 APOD 更新点，而不是固定几分钟。

    原来固定 300 秒：白天每 5 分钟就冷一次，用户隔一会儿再问就要重新抓一遍。
    按更新点算，当天已发布的图可以一直命中到次日更新前；当天还没发布则继续短缓存重试。
    """
    matched = _APOD_DATE.search(text)
    if not matched:
        return _MIN_LATEST_TTL
    try:
        day = Date.fromisoformat(matched.group(1))
    except ValueError:
        return _MIN_LATEST_TTL
    moment = now or datetime.now(timezone.utc)
    next_release = datetime.combine(day + timedelta(days=1), _APOD_RELEASE_UTC,
                                    tzinfo=timezone.utc)
    remaining = int((next_release - moment).total_seconds())
    if remaining <= 0:
        return _MIN_LATEST_TTL          # 已过更新点，手上这份可能不是最新
    return max(_MIN_LATEST_TTL, min(remaining, _MAX_LATEST_TTL))


@tool
def nasa_apod(date: str = "") -> str:
    """获取指定日期 APOD；不传日期取最新可用，以返回日期为准，自动使用可核验的后备源。"""
    key = f"nasa:apod:v6:{date or 'latest'}"
    cached = cache_get(key)
    if cached is not None:
        return cached
    try:
        text = apod(date)
        if not date:
            text += "\n查询语义：最新可用 APOD，以返回日期为准；当天可能尚未发布。"
    except Exception as exc:
        return tool_failure("NASA APOD 获取", exc,
                            "本次未取得可核实的 APOD，不要把站点模板或占位图当作该日期内容。可稍后重试或改用搜索。")
    cache_set(key, text, ttl=86400 if date else _latest_ttl(text))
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
