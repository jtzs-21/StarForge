"""人造卫星：从 CelesTrak 取 TLE，用 SGP4 扫出下一次过境。"""

import logging
import time

import httpx
import numpy as np
from skyfield.api import EarthSatellite, load, wgs84

logger = logging.getLogger("starforge")

_TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR={catnr}&FORMAT=tle"
_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
_TLE_TTL = 2 * 3600

_SATELLITES = {
    "国际空间站": 25544,
    "iss": 25544,
    "空间站": 25544,
    "天宫": 48274,
    "天宫空间站": 48274,
    "中国空间站": 48274,
    "css": 48274,
    "哈勃": 20580,
    "哈勃望远镜": 20580,
    "hubble": 20580,
}

_ts = load.timescale()
_tle_cache: dict[int, tuple[float, tuple[str, str, str]]] = {}


class SatelliteUnavailable(RuntimeError):
    """卫星编目数据取不到（网络或上游无此编号）。"""


_DISPLAY = {25544: "国际空间站", 48274: "天宫空间站", 20580: "哈勃望远镜"}


def display_name(catnr: int) -> str:
    """NORAD 编号 → 中文名。"""
    return _DISPLAY.get(catnr, f"NORAD {catnr}")


def catnr_of(name: str) -> int | None:
    """中文名/英文名 → NORAD 编号；不是卫星返回 None。"""
    return _SATELLITES.get(" ".join(name.split()).lower())


def fetch_tle(catnr: int) -> tuple[str, str, str]:
    """取 (名称, 第一行, 第二行)；两小时内复用。"""
    cached = _tle_cache.get(catnr)
    if cached and time.monotonic() - cached[0] < _TLE_TTL:
        return cached[1]

    try:
        resp = httpx.get(_TLE_URL.format(catnr=catnr), timeout=_TIMEOUT)
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    except Exception as exc:
        logger.warning("TLE 获取失败（%s）: %s", catnr, exc)
        raise SatelliteUnavailable(f"取不到 {catnr} 的轨道参数：{exc}") from exc

    if len(lines) < 3 or not lines[1].startswith("1 "):
        raise SatelliteUnavailable(f"上游没有 {catnr} 的轨道参数")
    tle = (lines[0], lines[1], lines[2])
    _tle_cache[catnr] = (time.monotonic(), tle)
    return tle


def build(catnr: int) -> EarthSatellite:
    """NORAD 编号 → Skyfield 卫星对象。"""
    name, line1, line2 = fetch_tle(catnr)
    return EarthSatellite(line1, line2, name, _ts)


def scan(satellite: EarthSatellite, lat: float, lon: float, start, hours_ahead: float,
         min_alt: float, step_seconds: float) -> list[dict]:
    """逐采样筛选高度、地面夜晚和卫星日照，切分连续潜在可见窗口。"""
    observer = wgs84.latlon(lat, lon)
    difference = satellite - observer
    count = int(hours_ahead * 3600 / step_seconds)

    moments = start + np.arange(count + 1) * step_seconds / 86400.0
    alt, az, distance = difference.at(moments).altaz()
    from starforge.sources.astronomy import _earth, _eph
    sunlight = np.asarray(satellite.at(moments).is_sunlit(_eph), dtype=bool)
    sun_alt = (_earth + observer).at(moments).observe(_eph["sun"]).apparent().altaz()[0].degrees
    visible = sunlight & (np.asarray(sun_alt) < 0)
    return _collect_passes(moments, alt.degrees, az.degrees, distance.km, visible, min_alt)


def _collect_passes(moments, altitudes, azimuths, distances, visible, min_alt: float) -> list[dict]:
    """仅把连续满足所有可见条件的采样组成同一窗口。"""
    passes: list[dict] = []
    current: list[tuple] = []
    for index, altitude in enumerate(altitudes):
        if altitude >= min_alt and visible[index]:
            current.append((moments[index], float(altitude), float(azimuths[index]), float(distances[index])))
        elif current:
            passes.append(_summarize(current))
            current = []
    if current:
        passes.append(_summarize(current))
    return passes


def _summarize(samples: list[tuple]) -> dict:
    """一段连续可见 → 起止时间 + 峰值。"""
    peak = max(samples, key=lambda s: s[1])
    return {
        "start": samples[0][0],
        "end": samples[-1][0],
        "peak_time": peak[0],
        "peak_alt": peak[1],
        "peak_az": peak[2],
        "peak_km": peak[3],
    }
