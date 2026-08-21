from datetime import timedelta

import httpx
from skyfield.api import load, wgs84
from skyfield.starlib import Star

from starforge.config import settings

_ts = load.timescale()
_eph = load("de421.bsp")
_earth = _eph["earth"]

_ALIASES = {
    "木星": "jupiter barycenter",
    "火星": "mars barycenter",
    "土星": "saturn barycenter",
    "金星": "venus barycenter",
    "月亮": "moon",
    "太阳": "sun",
}

_STARS = {
    "天狼星": Star(ra_hours=6.75, dec_degrees=-16.72),
    "织女星": Star(ra_hours=18.62, dec_degrees=38.78),
    "北极星": Star(ra_hours=2.53, dec_degrees=89.27),
    "参宿四": Star(ra_hours=5.92, dec_degrees=7.41),
    "大角星": Star(ra_hours=14.26, dec_degrees=19.18),
    "牛郎星": Star(ra_hours=19.85, dec_degrees=8.87),
}

_DIRS = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"]


def _az_text(az: float) -> str:
    return _DIRS[int((az + 22.5) // 45) % 8]


def _resolve_body(name: str):
    if name in _ALIASES:
        return _eph[_ALIASES[name]]
    if name in _STARS:
        return _STARS[name]
    if name in _eph.names():
        return _eph[name]
    raise ValueError(f"不认识「{name}」，支持太阳系天体或常见恒星（天狼星/织女星…）")


_CITY_FALLBACK = {
    "北京": (39.9, 116.4),
    "上海": (31.2, 121.5),
    "广州": (23.1, 113.3),
    "深圳": (22.5, 114.1),
    "成都": (30.6, 104.1),
    "杭州": (30.3, 120.2),
    "西安": (34.3, 108.9),
    "武汉": (30.6, 114.3),
}


def _resolve_location(location: str | tuple) -> tuple[float, float]:
    if isinstance(location, tuple):
        return location
    if location in _CITY_FALLBACK:
        return _CITY_FALLBACK[location]   # 预置城市离线可用，不依赖联网
    resp = httpx.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": location, "format": "json", "limit": 1},
        headers={"User-Agent": "StarForge Observation", "Accept-Language": "zh"},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data:
        raise ValueError(f"找不到城市：{location}")
    return float(data[0]["lat"]), float(data[0]["lon"])


def plan_observation(target: str, location: str | tuple = "北京", hours_ahead: int = 12) -> str:
    """生成观测计划：任意天体 + 任意地点（城市名/经纬度）。"""
    body = _resolve_body(target)
    lat, lon = _resolve_location(location)
    observer = _earth + wgs84.latlon(lat, lon)
    now = _ts.now()

    rows = []
    best = None
    for h in range(hours_ahead + 1):
        t = _ts.from_datetime(now.utc_datetime() + timedelta(hours=h))
        alt, az, _ = observer.at(t).observe(body).apparent().altaz()
        rows.append((h, alt.degrees, az.degrees))
        if alt.degrees > 0 and (best is None or alt.degrees > best[1]):
            best = (h, alt.degrees, az.degrees)

    if best is None:
        return f"{location}：未来 {hours_ahead} 小时内，{target} 不在地平线上，无法观测。"

    h, alt, az = best
    next_alt = rows[h + 1][1] if h + 1 < len(rows) else alt
    rising = next_alt >= alt
    time_txt = "现在（正是最佳时机）" if h == 0 else f"约 {h} 小时后"
    trend_txt = "目标正在上升，观测条件会越来越好。" if rising else "目标正在下落，请尽快观测，别错过窗口。"

    return (
        f"观测地点：{location}（{lat:.2f}, {lon:.2f}）\n"
        f"观测目标：{target}\n"
        f"最佳观测时间：{time_txt}\n"
        f"高度角：{alt:.0f}°（越高越清晰）\n"
        f"方向：朝{_az_text(az)}（方位角 {az:.0f}°）\n"
        f"趋势：{trend_txt}"
    )
