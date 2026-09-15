"""观星观测计划 — Skyfield 算天体坐标 + Open-Meteo Astronomy API 算日落/时区。

天体高度角/方位角：Skyfield 本地计算（离线可用，星历随 skyfield-data 包分发）。
日落/当地时间：Open-Meteo Astronomy API（免费无 key，timezone=auto 直接给当地时间）。
月相/月照：Skyfield almanac.moon_phase。
地理编码：预置城市离线可用；其他城市调 Nominatim（成功结果缓存，失败友好降级）。
"""

import logging
from datetime import timedelta, datetime, timezone as dt_timezone
from pathlib import Path

import httpx
from skyfield.api import load, wgs84
from skyfield.almanac import fraction_illuminated
from skyfield.starlib import Star
from skyfield_data import get_skyfield_data_path

logger = logging.getLogger("starforge")

# 星历（de421.bsp，16MB）随 skyfield-data 包一起装进来，`uv sync` 完就在，**不进仓库**。
#
# 两个坑，都是踩过的：
# 1. 不要写 `load("de421.bsp")` 这种相对文件名 —— 它只在该进程的 CWD 恰好是项目根时
#    才找得到，换个目录启动就崩。
# 2. 不要指望 skyfield 在文件缺失时自动下载 —— 它确实会去 JPL 拉，但
#    ssd.jpl.nasa.gov 在部分网络下完全不可达（实测连接超时），而这段代码在模块
#    导入时执行，失败会连累**整个应用**起不来，不只是观星功能。
_EPH_PATH = Path(get_skyfield_data_path()) / "de421.bsp"

_ts = load.timescale()
_eph = load(str(_EPH_PATH))
_earth = _eph["earth"]

_ALIASES = {
    "木星": "jupiter barycenter",
    "火星": "mars barycenter",
    "土星": "saturn barycenter",
    "金星": "venus barycenter",
    "水星": "mercury barycenter",
    "天王星": "uranus barycenter",
    "海王星": "neptune barycenter",
    "月亮": "moon",
    "月球": "moon",
    "太阳": "sun",
    "地球": "earth",
}

_STARS = {
    "天狼星": Star(ra_hours=6.75, dec_degrees=-16.72),
    "织女星": Star(ra_hours=18.62, dec_degrees=38.78),
    "北极星": Star(ra_hours=2.53, dec_degrees=89.27),
    "参宿四": Star(ra_hours=5.92, dec_degrees=7.41),
    "参宿七": Star(ra_hours=5.24, dec_degrees=-8.20),
    "大角星": Star(ra_hours=14.26, dec_degrees=19.18),
    "牛郎星": Star(ra_hours=19.85, dec_degrees=8.87),
    "心宿二": Star(ra_hours=16.49, dec_degrees=-26.43),
    "角宿一": Star(ra_hours=13.42, dec_degrees=-11.16),
    "北河三": Star(ra_hours=7.76, dec_degrees=28.03),
    "轩辕十四": Star(ra_hours=10.14, dec_degrees=11.97),
    "天津四": Star(ra_hours=20.69, dec_degrees=45.28),
}

_DIRS = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"]

# 月照比例（被照亮的比例，0=新月、1=满月）→ 月光干扰提示。
# 区间按**真实月照**单调递增划分，名称不区分盈/亏（提示的是月光干扰，
# 与月亮处于盈还是亏无关）。
#
# 原先用的是 moon_phase().degrees / 360 —— 那是**相位角**（0=新月、180=满月），
# 不是月照比例。实测（2026-01/02 逐日对质 Skyfield fraction_illuminated）
# 结论几乎是反的：满月夜（真实月照 1.000）被标成"盈凸月/月光较亮"、显示"月照 50%"，
# 而全月最暗的 01-17（真实月照 0.034）被标成"满月前后（月光强烈，暗天体难以观测）"。
_MOON_PHASES = [
    (0.03, "新月（几乎无月光，观星最佳）"),
    (0.35, "娥眉月或残月（月光较弱）"),
    (0.65, "弦月（月光中等，暗天体受影响）"),
    (0.97, "凸月（月光较亮）"),
    (1.01, "满月（月光强烈，暗天体难以观测）"),
]


def _az_text(az: float) -> str:
    return _DIRS[int((az + 22.5) // 45) % 8]


def _moon_phase_text(fraction: float) -> str:
    for th, text in _MOON_PHASES:
        if fraction <= th:
            return text
    return "月相异常"


def _visible_run(rows: list[tuple[int, float, float]], start: int) -> tuple[int, int]:
    """从 start 起连续可见（高度角 > 0）到第几个采样点。返回 (start, end)。

    抽成纯函数是为了能测：原先的"可见时长"直接在 plan_observation 里算，
    依赖 datetime.now()，没法对一个具体的夜晚做断言。
    """
    end = start
    while end + 1 < len(rows) and rows[end + 1][1] > 0:
        end += 1
    return start, end


def _resolve_body(name: str):
    if name in _ALIASES:
        return _eph[_ALIASES[name]]
    if name in _STARS:
        return _STARS[name]
    if name in _eph.names():
        return _eph[name]
    raise ValueError(f"不认识「{name}」，支持太阳系天体（行星/月亮/太阳）或常见恒星（天狼星/织女星…）")


# 预置城市坐标（离线可用）
_CITY_FALLBACK = {
    "北京": (39.9, 116.4),
    "上海": (31.2, 121.5),
    "广州": (23.1, 113.3),
    "深圳": (22.5, 114.1),
    "成都": (30.6, 104.1),
    "杭州": (30.3, 120.2),
    "西安": (34.3, 108.9),
    "武汉": (30.6, 114.3),
    "南京": (32.1, 118.8),
    "重庆": (29.6, 106.5),
    "香港": (22.3, 114.2),
    "拉萨": (29.7, 91.1),
}

# 在线地理编码成功结果缓存（本进程内：成功过的城市不再重复联网）
_geo_cache: dict[str, tuple[float, float]] = {}


def _resolve_location(location: str | tuple) -> tuple[float, float]:
    if isinstance(location, tuple):
        return location
    if location in _CITY_FALLBACK:
        return _CITY_FALLBACK[location]
    if location in _geo_cache:
        return _geo_cache[location]
    try:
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
        coords = (float(data[0]["lat"]), float(data[0]["lon"]))
        _geo_cache[location] = coords  # 成功才缓存
        return coords
    except ValueError:
        raise
    except Exception as exc:
        # 网络失败友好降级：告诉用户可用的替代方案
        logger.warning("地理编码失败（%s）: %s", location, exc)
        raise ValueError(
            f"无法查询「{location}」的坐标（网络原因）。"
            f"可改用预置城市（{'、'.join(list(_CITY_FALLBACK)[:5])} 等）或直接给经纬度。"
        )


def _fetch_sunset(lat: float, lon: float) -> tuple[datetime | None, int]:
    """Open-Meteo Astronomy API 查日落：返回 (日落 UTC 时间, 时区偏移秒)。

    失败返回 (None, 0)——跳过日落约束，不影响主体功能。
    """
    try:
        resp = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "daily": "sunrise,sunset", "timezone": "auto", "forecast_days": 1,
            },
            timeout=10,
        )
        resp.raise_for_status()
        d = resp.json()
        offset = int(d.get("utc_offset_seconds", 0))
        sunset_local = d["daily"]["sunset"][0]  # 本地时间串，如 "2026-08-31T18:35"
        sunset_utc = datetime.fromisoformat(sunset_local) - timedelta(seconds=offset)
        return sunset_utc.replace(tzinfo=dt_timezone.utc), offset
    except Exception as exc:
        logger.warning("日落查询失败（Open-Meteo）: %s", exc)
        return None, 0


def plan_observation(target: str, location: str | tuple = "北京", hours_ahead: int = 12) -> str:
    """生成观测计划：任意天体 + 任意地点（城市名/经纬度）。

    含日落约束（天黑后才算"最佳时机"）、当地时间、月相干扰提示、可见时长。
    """
    body = _resolve_body(target)
    lat, lon = _resolve_location(location)
    observer = _earth + wgs84.latlon(lat, lon)
    now_dt = datetime.now(dt_timezone.utc)

    sunset_utc, tz_offset = _fetch_sunset(lat, lon)

    rows = []
    best = None
    visible_since = None  # 第一次"天黑且在地平线上"的时刻（小时数）
    for h in range(hours_ahead + 1):
        t_dt = now_dt + timedelta(hours=h)
        t = _ts.from_datetime(t_dt)
        alt, az, _ = observer.at(t).observe(body).apparent().altaz()
        after_sunset = sunset_utc is None or t_dt >= sunset_utc
        rows.append((h, alt.degrees, az.degrees))
        if alt.degrees > 0 and after_sunset and (best is None or alt.degrees > best[1]):
            best = (h, alt.degrees, az.degrees)
        if visible_since is None and alt.degrees > 0 and after_sunset:
            visible_since = h

    # 月照比例 = 被照亮的比例（0=新月、1=满月）。用 fraction_illuminated，
    # 不能用 moon_phase().degrees/360（那是相位角，含义不同，见 _MOON_PHASES 注释）。
    try:
        phase_frac = fraction_illuminated(_eph, "moon", _ts.from_datetime(now_dt))
        moon_txt = f"月相：{_moon_phase_text(phase_frac)}（月照 {phase_frac:.0%}）"
    except Exception:
        moon_txt = "月相：暂无法计算"

    # 目标在天黑后仍不可见
    if best is None:
        reason = "不在地平线上或天未黑" if sunset_utc is not None else "不在地平线上"
        return (
            f"观测地点：{location}（{lat:.2f}, {lon:.2f}）\n"
            f"观测目标：{target}\n"
            f"未来 {hours_ahead} 小时内，{target} {reason}，无法观测。\n"
            f"{moon_txt}"
        )

    h, alt, az = best
    next_alt = rows[h + 1][1] if h + 1 < len(rows) else alt
    rising = next_alt >= alt
    time_txt = "现在（正是最佳时机）" if h == 0 else f"约 {h} 小时后"
    local = datetime.now(dt_timezone.utc) + timedelta(hours=h, seconds=tz_offset)
    local_txt = f"（当地时间约 {local:%m-%d %H:%M}）"
    trend_txt = "目标正在上升，观测条件会越来越好。" if rising else "目标正在下落，请尽快观测，别错过窗口。"
    # 可见时长 = 从首次可见起**连续**可见的小时数。
    # 原先写的是 hours_ahead - visible_since（从首次可见到窗口结束），
    # 对一个中途落下的目标会高报：凌晨 2 点升起、5 点落下的目标，
    # 12 小时窗口下会被说成"可见约 10 小时"。
    if visible_since is None:
        visible_txt = "可见时长：仅在当前时段可见"
    else:
        _, end = _visible_run(rows, visible_since)
        if end == visible_since:
            visible_txt = f"可见时长：不足 1 小时（从约 {visible_since} 小时后开始）"
        elif end == len(rows) - 1:
            # 一直到窗口末尾都还在地平线上：这是下界，不是总时长（再往后没算）
            visible_txt = f"可见时长：≥ {end - visible_since} 小时（窗口结束时仍在可见范围，从约 {visible_since} 小时后开始）"
        else:
            visible_txt = f"可见时长：约 {end - visible_since} 小时（从约 {visible_since} 小时后开始，之后落下）"

    sunset_txt = ""
    if sunset_utc is not None:
        until_sunset = (sunset_utc - now_dt).total_seconds() / 3600
        if until_sunset > 0:
            sunset_txt = f"\n日落：约 {until_sunset:.1f} 小时后（天黑后才适合观星）"

    return (
        f"观测地点：{location}（{lat:.2f}, {lon:.2f}）\n"
        f"观测目标：{target}\n"
        f"最佳观测时间：{time_txt} {local_txt}\n"
        f"高度角：{alt:.0f}°（越高越清晰）\n"
        f"方向：朝{_az_text(az)}（方位角 {az:.0f}°）\n"
        f"趋势：{trend_txt}\n"
        f"{visible_txt}\n"
        f"{moon_txt}"
        f"{sunset_txt}"
    )
