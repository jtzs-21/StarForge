"""今晚看什么：在本地目录里挑出当天夜里高度够、够亮、离月亮远的目标。"""

from datetime import datetime, timedelta, timezone

import numpy as np
from skyfield import almanac
from skyfield.api import wgs84

from starforge.sources.astronomy import (
    _az_text, _earth, _eph, _resolve_place, _ts, _utc_offset,
)
from starforge.sources.sky_catalog import get_catalog

MIN_ALT = 25.0
MIN_SAMPLES_ABOVE = 3
MAX_MAG = 4.5
MOON_SEP = 45.0
STEP_MINUTES = 20
PLANET_BONUS = 30.0
DSO_BONUS = 10.0


def _dark_window(lat: float, lon: float, now: datetime) -> tuple[datetime, datetime] | None:
    """返回未来一天中太阳低于地平线 18° 的连续时段，无暗夜返回 None。"""
    topos = wgs84.latlon(lat, lon)
    twilight = almanac.dark_twilight_day(_eph, topos)
    t0 = _ts.from_datetime(now)
    end = now + timedelta(hours=24)
    times, events = almanac.find_discrete(t0, _ts.from_datetime(end), twilight)
    start = now if int(twilight(t0)) == 0 else None
    for t, event in zip(times, events):
        if event == 0:
            start = t.utc_datetime()
        elif start is not None:
            return start, t.utc_datetime()
    return (start, end) if start is not None else None



def _precess(ra_deg, dec_deg, jd: float) -> tuple[np.ndarray, np.ndarray]:
    """J2000 赤道坐标岁差到指定儒略日（Meeus 21.4），把系统性偏差压到角秒级。"""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    t = (jd - 2451545.0) / 36525.0
    zeta = np.radians((2306.2181 * t + 0.30188 * t ** 2 + 0.017998 * t ** 3) / 3600.0)
    z = np.radians((2306.2181 * t + 1.09468 * t ** 2 + 0.018203 * t ** 3) / 3600.0)
    theta = np.radians((2004.3109 * t - 0.42665 * t ** 2 - 0.041833 * t ** 3) / 3600.0)

    a = np.cos(dec) * np.sin(ra + zeta)
    b = np.cos(theta) * np.cos(dec) * np.cos(ra + zeta) - np.sin(theta) * np.sin(dec)
    c = np.sin(theta) * np.cos(dec) * np.cos(ra + zeta) + np.cos(theta) * np.sin(dec)
    return (np.degrees(z + np.arctan2(a, b))) % 360.0, np.degrees(np.arcsin(np.clip(c, -1.0, 1.0)))


def _altaz(ra_deg, dec_deg, lat: float, lst_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """赤道坐标 → 地平坐标的批量换算（配合 _precess，实测与 Skyfield 差 < 0.05°）。"""
    lst = np.atleast_1d(np.asarray(lst_deg, dtype=float))
    hour_angle = np.radians(lst[None, :] - np.asarray(ra_deg)[:, None])
    dec = np.radians(np.asarray(dec_deg))[:, None]
    phi = np.radians(lat)
    sin_alt = np.sin(dec) * np.sin(phi) + np.cos(dec) * np.cos(phi) * np.cos(hour_angle)
    alt = np.degrees(np.arcsin(np.clip(sin_alt, -1.0, 1.0)))
    az = np.degrees(np.arctan2(
        -np.cos(dec) * np.sin(hour_angle),
        np.sin(dec) * np.cos(phi) - np.cos(dec) * np.sin(phi) * np.cos(hour_angle),
    ))
    return alt, az % 360.0


def _moon(lat: float, lon: float, now: datetime) -> dict:
    """月照比例、月亮此刻的地平坐标与 J2000 赤道坐标。"""
    from skyfield.almanac import fraction_illuminated

    t = _ts.from_datetime(now)
    observer = _earth + wgs84.latlon(lat, lon)
    alt, az, _ = observer.at(t).observe(_eph["moon"]).apparent().altaz()
    ra, dec, _ = _earth.at(t).observe(_eph["moon"]).apparent().radec(epoch=2451545.0)
    return {
        "illum": fraction_illuminated(_eph, "moon", t),
        "alt": alt.degrees,
        "az": az.degrees,
        "ra": ra.hours * 15.0,
        "dec": dec.degrees,
    }


def _separation(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """两个赤道坐标的球面角距（度）。"""
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    cos_sep = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return float(np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0))))


def _planets(at: datetime) -> list[dict]:
    """太阳系主要天体在指定时刻的 J2000 赤道坐标。"""
    bodies = [
        ("木星", "jupiter barycenter", -2.5), ("金星", "venus barycenter", -4.0),
        ("土星", "saturn barycenter", 0.7), ("火星", "mars barycenter", 0.5),
        ("水星", "mercury barycenter", 0.0), ("天王星", "uranus barycenter", 5.7),
        ("海王星", "neptune barycenter", 7.8),
    ]
    t = _ts.from_datetime(at)
    out = []
    for name, key, magnitude in bodies:
        ra, dec, _ = _earth.at(t).observe(_eph[key]).apparent().radec(epoch=2451545.0)
        out.append({"kind": "planet", "zh": name, "ra": ra.hours * 15.0,
                    "dec": dec.degrees, "vmag": magnitude, "desig": None})
    return out


def recommend(location: str | tuple = "北京", limit: int = 6) -> dict:
    """返回今晚值得看的若干目标，按「高度 + 亮度 + 类型 - 月光干扰」排序。"""
    lat, lon, tz = _resolve_place(location)
    now = datetime.now(timezone.utc)
    window = _dark_window(lat, lon, now)
    offset = _utc_offset(tz, lon, now)
    if window is None:
        return {"window": None, "offset": offset, "moon": {}, "items": [],
                "reason": "未来 24 小时内没有天文暗夜，不推荐暗夜观测目标。"}
    start, end = window
    limit = max(1, min(int(limit), 12))

    moments, slot = [], start
    while slot <= end:
        moments.append(slot)
        slot += timedelta(minutes=STEP_MINUTES)
    if not moments:
        return {"window": (start, end), "offset": offset, "moon": {}, "items": []}

    times = _ts.from_datetimes(moments)
    lst = np.asarray(times.gast) * 15.0 + lon
    epoch_jd = float(np.mean(times.tt))

    catalog = get_catalog()
    candidates = [
        {"kind": "star", **e} for e in catalog.stars
        if (e.get("zh") or e.get("iau")) and e.get("vmag") is not None and e["vmag"] <= MAX_MAG
    ]
    candidates += [{"kind": "dso", **e} for e in catalog.dsos]
    candidates += _planets(start + (end - start) / 2)
    if not candidates:
        return {"window": (start, end), "offset": offset, "moon": {}, "items": []}

    ra_now, dec_now = _precess([c["ra"] for c in candidates], [c["dec"] for c in candidates], epoch_jd)
    alt, az = _altaz(ra_now, dec_now, lat, lst)
    moon = _moon(lat, lon, now)

    scored = []
    for index, entry in enumerate(candidates):
        track = alt[index]
        peak = int(np.argmax(track))
        best_alt = float(track[peak])
        above = int(np.sum(track >= MIN_ALT - 5))
        if best_alt < MIN_ALT or (entry["kind"] != "planet" and above < MIN_SAMPLES_ABOVE):
            continue
        vmag = entry.get("vmag")
        brightness = max(0.0, 6.0 - (vmag if vmag is not None else 6.0))
        bonus = {"planet": PLANET_BONUS, "dso": DSO_BONUS}.get(entry["kind"], 0.0)
        penalty = 0.0
        angular = _separation(entry["ra"], entry["dec"], moon["ra"], moon["dec"])
        if moon["illum"] > 0.5 and angular < MOON_SEP:
            penalty = 45.0 if entry["kind"] != "planet" else 10.0
        score = 40.0 * min(best_alt, 60.0) / 60.0 + brightness * 8.0 + bonus - penalty
        scored.append({
            "entry": entry, "score": score, "peak_time": moments[peak],
            "alt": best_alt, "az": float(az[index][peak]), "vmag": vmag, "moon_sep": angular,
        })

    scored.sort(key=lambda item: item["score"], reverse=True)
    picked: list[dict] = []
    for item in scored:
        too_close = any(
            _separation(item["entry"]["ra"], item["entry"]["dec"],
                        other["entry"]["ra"], other["entry"]["dec"]) < 10.0
            for other in picked
        )
        if too_close:
            continue
        picked.append(item)
        if len(picked) >= limit:
            break

    items = [{
        "name": item["entry"].get("zh") or item["entry"].get("iau") or item["entry"].get("id"),
        "latin": item["entry"].get("iau"),
        "desig": item["entry"].get("desig"),
        "kind": item["entry"]["kind"],
        "time": item["peak_time"],
        "alt": item["alt"],
        "az": item["az"],
        "vmag": item["vmag"],
        "moon_sep": item["moon_sep"],
        "ra": item["entry"]["ra"],
        "dec": item["entry"]["dec"],
    } for item in picked]
    return {"window": (start, end), "offset": offset, "moon": moon, "items": items}


def format_tonight(location: str, result: dict) -> str:
    """把推荐结果排成给人看的几行（时间换算到当地）。"""
    items = result.get("items") or []
    if not items:
        return f"{location}：{result.get('reason') or '今晚没有算得出合适目标。'}"
    start, end = result["window"]
    offset = timedelta(seconds=result.get("offset", 0))
    moon = result.get("moon") or {}
    illum = moon.get("illum", 0.0)
    kind_text = {"planet": "太阳系", "dso": "深空", "star": "恒星"}
    lines = [
        f"今晚（{location}）可用时段：{start + offset:%m-%d %H:%M} → {end + offset:%m-%d %H:%M}"
        f"（当地时间，太阳低于地平线 18° 的天文暗夜）",
        f"月相：月照 {illum:.0%}" + ("，暗弱天体受影响" if illum > 0.5 else "，适合看暗天体"),
        "",
    ]
    for index, item in enumerate(items, 1):
        vmag = "—" if item["vmag"] is None else f"{item['vmag']:.1f} 等"
        latin = f"（{item['latin']}）" if item["latin"] and item["latin"] != item["name"] else ""
        desig = f" · {item['desig']}" if item["desig"] else ""
        lines.append(
            f"{index}. {item['name']}{latin}｜{item['time'] + offset:%H:%M} 最高 {item['alt']:.0f}°，"
            f"朝{_az_text(item['az'])}｜{kind_text.get(item['kind'], '')}{desig} · {vmag}"
        )
    return "\n".join(lines)
