"""今晚看什么：批量几何换算的正确性与排序规则（离线）。"""

import re
from datetime import datetime, timedelta, timezone

import pytest
from skyfield.api import wgs84
from skyfield.starlib import Star

from starforge.sources import tonight as tonight_mod
from starforge.sources.astronomy import _earth, _ts
from starforge.sources.sky_catalog import get_catalog
from starforge.sources.tonight import _altaz, _precess, _separation, format_tonight, recommend


def _star(entry: dict) -> Star:
    return Star(ra_hours=entry["ra"] / 15.0, dec_degrees=entry["dec"],
                ra_mas_per_year=entry.get("pmra") or 0.0,
                dec_mas_per_year=entry.get("pmdec") or 0.0)


def test_batch_altaz_matches_skyfield():
    """批量公式与 Skyfield 的差值必须很小 —— 差太多说明公式或时角写错了。"""
    catalog = get_catalog()
    picks = [e for e in catalog.stars if e.get("iau") in ("Vega", "Sirius", "Polaris", "Rigel")]
    assert len(picks) == 4
    moment = datetime(2026, 10, 21, 14, 0, tzinfo=timezone.utc)
    times = _ts.from_datetimes([moment])
    lst = times.gast * 15.0 + 116.4

    ra, dec = _precess([e["ra"] for e in picks], [e["dec"] for e in picks], float(times.tt[0]))
    alt, az = _altaz(ra, dec, 39.9, lst)
    observer = _earth + wgs84.latlon(39.9, 116.4)
    for index, entry in enumerate(picks):
        real_alt, real_az, _ = observer.at(times[0]).observe(_star(entry)).apparent().altaz()
        assert abs(alt[index][0] - real_alt.degrees) < 0.1, entry["iau"]
        gap = abs((az[index][0] - real_az.degrees + 180) % 360 - 180)
        assert gap < 0.1, entry["iau"]


def test_separation_handles_wraparound():
    """跨 0° 赤经的角距不能算成 350°。"""
    assert _separation(359.0, 0.0, 1.0, 0.0) == pytest.approx(2.0, abs=0.01)
    assert _separation(0.0, 90.0, 180.0, 90.0) == pytest.approx(0.0, abs=0.01)


@pytest.fixture
def frozen(monkeypatch):
    """冻结时钟 + 桩掉时区查询，让推荐结果可复现。"""

    class _FixedNow(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 21, 9, 11, tzinfo=timezone.utc)

    monkeypatch.setattr(tonight_mod, "datetime", _FixedNow)
    yield


def test_recommend_prefers_bright_planets(frozen):
    """又亮又是行星的目标应排在前列，而不是被 89° 的冷门星挤掉。"""
    names = [item["name"] for item in recommend("北京", limit=6)["items"]]
    assert names, "不该返回空列表"
    assert any(name in ("木星", "土星", "金星") for name in names[:3]), names


def test_recommend_respects_limit_and_dedupes(frozen):
    """数量上限有效，且不会给出两个挨在一起的同款目标。"""
    items = recommend("北京", limit=4)["items"]
    assert len(items) <= 4
    for i, first in enumerate(items):
        for second in items[i + 1:]:
            assert _separation(first["ra"], first["dec"], second["ra"], second["dec"]) >= 10.0


def test_recommend_items_are_above_horizon(frozen):
    """推荐的目标在当夜必须真的升到 25° 以上。"""
    for item in recommend("北京", limit=6)["items"]:
        assert item["alt"] >= 25.0, item


def test_window_is_at_night(frozen):
    """可用时段必须落在夜里：当地 17:00 之后开始，次日 07:00 之前结束。"""
    result = recommend("北京", limit=3)
    offset = timedelta(seconds=result["offset"])
    start, end = result["window"]
    assert (start + offset).hour >= 17
    assert (end + offset).hour <= 7


def test_format_shows_local_time(frozen):
    """输出用当地时间，不是 UTC —— 否则会把下午的 UTC 时刻印成观测时间。"""
    text = format_tonight("北京", recommend("北京", limit=3))
    assert "当地时间" in text and "月相" in text
    hours = [int(h) for h in re.findall(r"｜(\d{2}):", text)]
    assert hours, text
    assert all(hour >= 17 or hour <= 6 for hour in hours), text


def test_dark_window_covers_current_night_after_midnight():
    """午夜后运行不能退回「未来 6 小时」兜底：当前这一夜要算到天亮前。"""
    from starforge.sources.tonight import _dark_window

    now = datetime(2026, 10, 21, 14, 31, tzinfo=timezone.utc)  # 北京 22:31
    start, end = _dark_window(39.9, 116.4, now)
    assert start == now, f"已入夜却没从当前时刻开始: {start}"
    assert end - start > timedelta(hours=5), f"可用时段被截短: {start} → {end}"
