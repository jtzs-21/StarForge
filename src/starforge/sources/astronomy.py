"""观星观测计划 — Skyfield 算天体坐标 + 本地星历算日落/时区。"""

import json
import logging
from datetime import timedelta, datetime, timezone as dt_timezone
from pathlib import Path

from skyfield import almanac
from skyfield.api import load, wgs84
from skyfield.almanac import fraction_illuminated
from skyfield.starlib import Star
from skyfield_data import get_skyfield_data_path

from starforge.sources.sky_resolver import Target, resolve

logger = logging.getLogger("starforge")

_EPH_PATH = Path(get_skyfield_data_path()) / "de421.bsp"

_ts = load.timescale()
_eph = load(str(_EPH_PATH))
_earth = _eph["earth"]

_DIRS = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"]

_SAT_MIN_ALT = 10.0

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
    """从 start 起连续可见（高度角 > 0）到第几个采样点。返回 (start, end)。"""
    end = start
    while end + 1 < len(rows) and rows[end + 1][1] > 0:
        end += 1
    return start, end


def _resolve_body(target: Target):
    """Target → Skyfield 可观测对象；观测者自身不可作为目标。"""
    if target.kind == "planet":
        if target.canonical == "earth":
            raise ValueError("观测目标不能是地球本身（观测者就站在上面），试试月亮、行星或恒星")
        return _eph[target.canonical]
    if target.kind not in ("star", "dso"):
        raise ValueError(f"「{target.query}」不是可计算坐标的天体")
    return Star(
        ra_hours=target.ra / 15.0,
        dec_degrees=target.dec,
        ra_mas_per_year=target.pmra or 0.0,
        dec_mas_per_year=target.pmdec or 0.0,
    )


_CITY_DIR = Path(__file__).resolve().parent.parent / "catalog"
_city_cache: dict[str, dict] | None = None
_city_zh_cache: dict[str, str] | None = None


def _cities() -> dict[str, dict]:
    """内置城市表（GeoNames 生成），首次使用时加载。"""
    global _city_cache
    if _city_cache is None:
        _city_cache = json.loads((_CITY_DIR / "cities.json").read_text(encoding="utf-8"))["cities"]
    return _city_cache


def _city_zh() -> dict[str, str]:
    """中文城市名 → 查表键。"""
    global _city_zh_cache
    if _city_zh_cache is None:
        _city_zh_cache = json.loads((_CITY_DIR / "cities_zh.json").read_text(encoding="utf-8"))
    return _city_zh_cache


def _city_key(name: str) -> str:
    """城市名归一化成查表键：中文转拼音，英文去符号。"""
    from starforge.sources.sky_names import normalize

    if any("\u4e00" <= ch <= "\u9fff" for ch in name):
        from pypinyin import lazy_pinyin

        return "".join(lazy_pinyin(name)).lower()
    return normalize(name)


def _resolve_place(location: str | tuple) -> tuple[float, float, str | None]:
    """地点 → (纬度, 经度, 时区名)；只查内置表，不联网。"""
    if isinstance(location, tuple):
        lat, lon = location
        return float(lat), float(lon), None

    name = " ".join(str(location).split())
    # 「北京市」这类带行政后缀的写法也认：先按原名查，查不到再剥一个「市」
    for candidate in (name, name[:-1] if name.endswith("市") else None):
        if not candidate:
            continue
        key = _city_zh().get(candidate) or _city_key(candidate)
        entry = _cities().get(key) if key else None
        if entry is not None:
            return entry["lat"], entry["lon"], entry["tz"]
    raise ValueError(
        f"不认识地点「{location}」。内置 {len(_cities())} 个城市（北京/上海/东京…），"
        f"也可以直接给经纬度，例如 (39.9, 116.4)"
    )


def _utc_offset(tz_name: str | None, lon: float, when: datetime) -> int:
    """时区偏移（秒）：有 IANA 时区就用它，否则按经度估。"""
    if tz_name:
        try:
            from zoneinfo import ZoneInfo

            return int(when.astimezone(ZoneInfo(tz_name)).utcoffset().total_seconds())
        except Exception:
            pass
    return int(round(lon / 15.0)) * 3600


def _sun_times(lat: float, lon: float, tz_name: str | None = None) -> tuple[datetime | None, int]:
    """本地星历算下一次日落：返回 (日落 UTC, 时区偏移秒)，只用于文案与本地时间换算。"""
    now = datetime.now(dt_timezone.utc)
    offset = _utc_offset(tz_name, lon, now)
    try:
        topos = wgs84.latlon(lat, lon)
        times, events = almanac.find_discrete(
            _ts.from_datetime(now),
            _ts.from_datetime(now + timedelta(hours=36)),
            almanac.sunrise_sunset(_eph, topos),
        )
        sunsets = [t.utc_datetime() for t, event in zip(times, events)
                   if event == 0 and t.utc_datetime() >= now]
        return (sunsets[0] if sunsets else None), offset
    except Exception as exc:
        logger.warning("本地日落计算失败（%s, %s）: %s", lat, lon, exc)
        return None, offset


def _sun_altitude(observer, t) -> float:
    """太阳在观测点的高度角（度），用来判断这一刻天是否黑。"""
    return observer.at(t).observe(_eph["sun"]).apparent().altaz()[0].degrees


def _is_dark(observer, t) -> bool:
    """这一刻太阳是否在地平线下。按时刻逐点判断，才能跨过日出/日落。"""
    return _sun_altitude(observer, t) < 0


def _plan_satellite(tgt: Target, location: str | tuple, hours_ahead: int) -> str:
    """人造卫星：按过境窗口输出，不走整点采样。"""
    from starforge.sources.sky_satellite import SatelliteUnavailable, build, scan

    lat, lon, tz = _resolve_place(location)
    head = f"观测地点：{location}（{lat:.2f}, {lon:.2f}）\n观测目标：{tgt.label}（{tgt.detail}）\n"
    try:
        satellite = build(int(tgt.canonical))
    except SatelliteUnavailable as exc:
        raise ValueError(f"{tgt.label}的轨道参数暂时取不到，稍后再试") from exc

    now_dt = datetime.now(dt_timezone.utc)
    observer = _earth + wgs84.latlon(lat, lon)
    passes = scan(satellite, lat, lon, _ts.from_datetime(now_dt), hours_ahead, _SAT_MIN_ALT, 30.0)
    _, tz_offset = _sun_times(lat, lon, tz)
    dark = [p for p in passes if _is_dark(observer, p["peak_time"])]

    if not dark:
        return head + f"未来 {hours_ahead} 小时内没有天黑后的过境（高度角需 ≥ {_SAT_MIN_ALT:.0f}°）。\n"

    best = max(dark, key=lambda p: p["peak_alt"])
    start = best["start"].utc_datetime() + timedelta(seconds=tz_offset)
    end = best["end"].utc_datetime() + timedelta(seconds=tz_offset)
    peak = best["peak_time"].utc_datetime() + timedelta(seconds=tz_offset)
    minutes = max(1, round((end - start).total_seconds() / 60))
    others = "、".join(
        f"{(p['peak_time'].utc_datetime() + timedelta(seconds=tz_offset)):%m-%d %H:%M}（{p['peak_alt']:.0f}°）"
        for p in dark if p is not best
    )
    return (
        f"{head}"
        f"未来 {hours_ahead} 小时内天黑后过境 {len(dark)} 次，最值得看的一次：\n"
        f"过境时间：{start:%m-%d %H:%M} → {end:%H:%M}（当地时间，约 {minutes} 分钟）\n"
        f"最高点：{peak:%H:%M}，高度角 {best['peak_alt']:.0f}°，朝{_az_text(best['peak_az'])}（方位角 {best['peak_az']:.0f}°）\n"
        f"距离：约 {best['peak_km']:.0f} km\n"
        f"提示：过境是快速移动的亮点，肉眼可见，不需要望远镜。\n"
        + (f"其余过境：{others}\n" if others else "")
    )


def _magnitude_hint(vmag: float) -> str:
    """星等 → 用什么看；暗到一定程度直接说看不到。"""
    if vmag <= 6.5:
        return "肉眼可见"
    if vmag <= 9.5:
        return "需要双筒或小望远镜"
    if vmag <= 12.0:
        return "需要较大口径望远镜"
    return "目前暗到业余设备基本看不到"


def _plan_smallbody(tgt: Target, location: str | tuple, hours_ahead: int) -> str:
    """小行星与彗星：向历表服务要一串位置，再自己算地平坐标。"""
    from starforge.sources.sky_smallbody import SmallBodyUnavailable, query

    lat, lon, tz = _resolve_place(location)
    head = f"观测地点：{location}（{lat:.2f}, {lon:.2f}）\n观测目标：{tgt.label}（{tgt.detail} · {tgt.canonical}）\n"
    step_hours = 2 if hours_ahead >= 6 else 1
    count = int(hours_ahead // step_hours) + 1
    now_dt = datetime.now(dt_timezone.utc)
    start = now_dt.replace(minute=0, second=0, microsecond=0)
    try:
        rows = query(tgt.canonical, tgt.body_type or "Asteroid", start, count, f"{step_hours}h")
    except SmallBodyUnavailable as exc:
        raise ValueError(f"{tgt.label}的历表暂时取不到，稍后再试") from exc

    observer = _earth + wgs84.latlon(lat, lon)
    samples = []
    for row in rows:
        body = Star(ra_hours=row["ra_hours"], dec_degrees=row["dec_degrees"])
        t = _ts.from_datetime(row["time"])
        alt, az, _ = observer.at(t).observe(body).apparent().altaz()
        samples.append({**row, "alt": alt.degrees, "az": az.degrees,
                        "dark": _is_dark(observer, t)})

    _, tz_offset = _sun_times(lat, lon, tz)
    visible = [s for s in samples if s["alt"] > 0 and s["dark"]]
    if not visible:
        return head + f"未来 {hours_ahead} 小时内不在地平线以上（或天还没黑），暂时看不到。\n"

    best = max(visible, key=lambda s: s["alt"])
    local = best["time"] + timedelta(seconds=tz_offset)
    hours_out = (best["time"] - now_dt).total_seconds() / 3600
    still_rising = best is visible[-1] and best is samples[-1]
    if hours_out < 0.5:
        when = f"最佳观测时间：现在（正是最佳时机）（当地时间约 {local:%m-%d %H:%M}）"
    elif still_rising:
        when = f"观测窗口：{hours_out:.0f} 小时内仍在升高，真正最佳时刻可能在窗口之外（当地时间约 {local:%m-%d %H:%M}）"
    else:
        when = f"最佳观测时间：约 {hours_out:.0f} 小时后（当地时间约 {local:%m-%d %H:%M}）"
    return (
        f"{head}"
        f"{when}\n"
        f"高度角：{best['alt']:.0f}°（越高越清晰）\n"
        f"方向：朝{_az_text(best['az'])}（方位角 {best['az']:.0f}°）\n"
        f"星等：{best['vmag']:.1f} 等（{_magnitude_hint(best['vmag'])}）\n"
        f"距离：{best['distance_au']:.2f} 天文单位\n"
        f"说明：位置取自 IMCCE 历表（含摄动），按采样时刻逐点计算；移动天体每小时都在走，出发前再看一眼。\n"
    )


def plan_observation(target: str, location: str | tuple = "北京", hours_ahead: int = 12) -> str:
    """生成观测计划：任意天体 + 任意地点（城市名/经纬度）。"""
    return plan_resolved_observation(resolve(target), location, hours_ahead, requested_name=target)


def plan_resolved_observation(
    tgt: Target, location: str | tuple, hours_ahead: int = 12, *, requested_name: str,
) -> str:
    """根据已解析的天体生成观测计划，保留用户输入用于不可见提示。"""
    if tgt.kind == "satellite":
        return _plan_satellite(tgt, location, hours_ahead)
    if tgt.kind == "smallbody":
        return _plan_smallbody(tgt, location, hours_ahead)
    body = _resolve_body(tgt)
    label = f"{tgt.label}（{tgt.detail}）" if tgt.detail else tgt.label
    lat, lon, tz = _resolve_place(location)
    observer = _earth + wgs84.latlon(lat, lon)
    now_dt = datetime.now(dt_timezone.utc)

    sunset_utc, tz_offset = _sun_times(lat, lon, tz)
    dark_now = _is_dark(observer, _ts.from_datetime(now_dt))

    rows = []
    actual_alts = []
    best = None
    visible_since = None
    for h in range(hours_ahead + 1):
        t_dt = now_dt + timedelta(hours=h)
        t = _ts.from_datetime(t_dt)
        alt, az, _ = observer.at(t).observe(body).apparent().altaz()
        actual_alts.append(alt.degrees)
        # 白天/晨昏蒙影不算可观测：记账成 -90，最佳时刻与可见区间都据此判断。
        visible_alt = alt.degrees if _is_dark(observer, t) else -90.0
        rows.append((h, visible_alt, az.degrees))
        if visible_alt > 0 and (best is None or visible_alt > best[1]):
            best = (h, visible_alt, az.degrees)
        if visible_since is None and visible_alt > 0:
            visible_since = h
    observable = [i for i, row in enumerate(rows) if row[1] > 0]

    try:
        phase_frac = fraction_illuminated(_eph, "moon", _ts.from_datetime(now_dt))
        moon_txt = f"月相：{_moon_phase_text(phase_frac)}（月照 {phase_frac:.0%}）"
    except Exception:
        moon_txt = "月相：暂无法计算"

    if best is None:
        reason = "不在地平线上或天未黑" if any(a > 0 for a in actual_alts) else "不在地平线上"
        return (
            f"观测地点：{location}（{lat:.2f}, {lon:.2f}）\n"
            f"观测目标：{label}\n"
            f"未来 {hours_ahead} 小时内，{requested_name} {reason}，无法观测。\n"
            f"{moon_txt}"
        )

    h, alt, az = best
    next_alt = actual_alts[h + 1] if h + 1 < len(actual_alts) else alt
    rising = next_alt >= alt
    # 「窗口末尾」指最后一个可观测采样点，而不是 hours_ahead：天亮后的采样不算。
    at_window_end = h == observable[-1]
    local = now_dt + timedelta(hours=h, seconds=tz_offset)
    local_txt = f"（当地时间约 {local:%m-%d %H:%M}）"
    if h == 0:
        best_txt = f"最佳观测时间：现在（正是最佳时机）{local_txt}"
    elif at_window_end and rising:
        best_txt = f"观测窗口：{h} 小时内仍在升高，真正最佳时刻可能在窗口之外{local_txt}"
    else:
        best_txt = f"最佳观测时间：约 {h} 小时后{local_txt}"
    trend_txt = "目标正在上升，观测条件会越来越好。" if rising else "目标正在下落，请尽快观测，别错过窗口。"
    if visible_since is None:
        visible_txt = "可见时长：仅在当前时段可见"
    else:
        _, end = _visible_run(rows, visible_since)
        if end == visible_since:
            visible_txt = f"可见时长：不足 1 小时（从约 {visible_since} 小时后开始）"
        elif end == len(rows) - 1:
            visible_txt = f"可见时长：≥ {end - visible_since} 小时（窗口结束时仍在可见范围，从约 {visible_since} 小时后开始）"
        elif actual_alts[end + 1] <= 0:
            visible_txt = f"可见时长：约 {end - visible_since} 小时（从约 {visible_since} 小时后开始，之后落下）"
        else:
            visible_txt = f"可见时长：约 {end - visible_since} 小时（从约 {visible_since} 小时后开始，之后天亮）"

    sunset_txt = ""
    if sunset_utc is not None and not dark_now:
        until_sunset = (sunset_utc - now_dt).total_seconds() / 3600
        if until_sunset > 0:
            sunset_txt = f"\n日落：约 {until_sunset:.1f} 小时后（天黑后才适合观星）"

    return (
        f"观测地点：{location}（{lat:.2f}, {lon:.2f}）\n"
        f"观测目标：{label}\n"
        f"{best_txt}\n"
        f"高度角：{alt:.0f}°（越高越清晰）\n"
        f"方向：朝{_az_text(az)}（方位角 {az:.0f}°）\n"
        f"趋势：{trend_txt}\n"
        f"{visible_txt}\n"
        f"{moon_txt}"
        f"{sunset_txt}"
    )
