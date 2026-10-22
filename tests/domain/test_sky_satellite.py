"""人造卫星：名称识别、TLE 取用与过境输出（全部离线，网络与几何都桩掉）。"""

from datetime import datetime, timezone

import pytest

from starforge.sources import sky_satellite as sat_mod
from starforge.sources.astronomy import plan_observation
from starforge.sources.sky_satellite import SatelliteUnavailable, catnr_of, display_name, fetch_tle
from starforge.sources.sky_resolver import resolve

_TLE_TEXT = (
    "ISS (ZARYA)\n"
    "1 25544U 98067A   26293.66080995  .00008635  00000+0  16489-3 0  9997\n"
    "2 25544  51.6326  39.1774 0006750 287.9320  72.0932 15.48959761591200\n"
)


@pytest.fixture(autouse=True)
def clear_tle():
    sat_mod._tle_cache.clear()
    yield
    sat_mod._tle_cache.clear()


def test_shadow_interrupts_an_otherwise_continuous_pass():
    passes = sat_mod._collect_passes(
        list(range(5)), [40] * 5, [180] * 5, [400] * 5,
        [True, True, False, True, True], 10,
    )
    assert [(p["start"], p["end"]) for p in passes] == [(0, 1), (3, 4)]


def test_no_sunlit_samples_means_no_visible_pass():
    assert sat_mod._collect_passes([0, 1], [60, 70], [180, 180], [400, 400],
                                   [False, False], 10) == []


def test_chinese_and_english_names_map_to_norad_number():
    """「国际空间站」「ISS」必须是同一颗；不是卫星的返回 None。"""
    assert catnr_of("国际空间站") == 25544
    assert catnr_of("ISS") == 25544
    assert catnr_of("月亮") is None


def test_display_name_prefers_chinese():
    assert display_name(25544) == "国际空间站"


def test_resolver_marks_satellites(monkeypatch):
    """卫星不进星表，但要能被识别成 satellite 类型。"""
    target = resolve("国际空间站")
    assert target.kind == "satellite" and target.canonical == "25544"


def test_fetch_tle_parses_three_lines(monkeypatch):
    """CelesTrak 返回三行文本；第二行必须以「1 」开头才算有效。"""

    class _Resp:
        text = _TLE_TEXT

        def raise_for_status(self):
            return None

    monkeypatch.setattr(sat_mod.httpx, "get", lambda url, timeout: _Resp())
    name, line1, line2 = fetch_tle(25544)
    assert name == "ISS (ZARYA)" and line1.startswith("1 ") and line2.startswith("2 ")


def test_fetch_tle_rejects_upstream_junk(monkeypatch):
    """上游回「No GP data found」这类文本时不能当成 TLE。"""

    class _Resp:
        text = "No GP data found"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(sat_mod.httpx, "get", lambda url, timeout: _Resp())
    with pytest.raises(SatelliteUnavailable):
        fetch_tle(25544)


def test_network_error_is_reported_as_unavailable(monkeypatch):
    def _boom(url, timeout):
        raise OSError("dns fail")

    monkeypatch.setattr(sat_mod.httpx, "get", _boom)
    with pytest.raises(SatelliteUnavailable):
        fetch_tle(25544)


def test_plan_satellite_reports_pass_window(monkeypatch):
    """有过境时输出起止时间与峰值，而不是整点采样的「最佳时刻」。"""
    import starforge.sources.astronomy as A

    start = sat_mod._ts.from_datetime(datetime(2026, 2, 2, 12, 0, tzinfo=timezone.utc))
    fake = [{
        "start": start, "end": start + 6 / 1440, "peak_time": start + 3 / 1440,
        "peak_alt": 62.0, "peak_az": 220.0, "peak_km": 412.0,
    }]
    class Satellite:
        def at(self, _):
            return type("Position", (), {"is_sunlit": lambda self, eph: True})()
    monkeypatch.setattr(sat_mod, "build", lambda catnr: Satellite())
    monkeypatch.setattr(sat_mod, "scan", lambda *a, **k: fake)
    monkeypatch.setattr(A, "_sun_times", lambda lat, lon, tz=None: (None, 8 * 3600))
    monkeypatch.setattr(A, "_sun_altitude", lambda observer, t: -20.0)

    out = plan_observation("国际空间站", "北京")
    assert "过境时间" in out and "高度角 62°" in out, out
    assert "最佳观测时间" not in out, "卫星不该报「最佳观测时间」"


def test_plan_satellite_without_dark_pass(monkeypatch):
    """天黑后没有过境要明说，不能报一个白天的时间。"""
    import starforge.sources.astronomy as A

    start = sat_mod._ts.from_datetime(datetime(2026, 2, 2, 12, 0, tzinfo=timezone.utc))
    fake = [{
        "start": start, "end": start + 6 / 1440, "peak_time": start + 3 / 1440,
        "peak_alt": 62.0, "peak_az": 220.0, "peak_km": 412.0,
    }]
    class Satellite:
        def at(self, _):
            return type("Position", (), {"is_sunlit": lambda self, eph: True})()
    monkeypatch.setattr(sat_mod, "build", lambda catnr: Satellite())
    monkeypatch.setattr(sat_mod, "scan", lambda *a, **k: fake)
    monkeypatch.setattr(A, "_sun_times", lambda lat, lon, tz=None: (None, 8 * 3600))
    monkeypatch.setattr(A, "_sun_altitude", lambda observer, t: 12.0)

    out = plan_observation("国际空间站", "北京")
    assert "没有天黑后且卫星受阳光照射的过境" in out, out
