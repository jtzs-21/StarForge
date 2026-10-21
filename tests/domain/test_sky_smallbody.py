"""小行星与彗星：历表解析与观测输出（网络桩掉，离线）。"""

from datetime import datetime, timezone

import pytest

from starforge.sources import sky_smallbody
from starforge.sources.astronomy import plan_observation
from starforge.sources.sky_resolver import resolve
from starforge.sources.sky_smallbody import SmallBodyUnavailable, parse, query

_PAYLOAD = {
    "data": [
        {"Date": "2026-10-21T12:00:00.000", "RA": "+07:29:26.55948", "DEC": "+23:38:01.7186",
         "Dobs": 2.3406, "VMag": 8.37},
        {"Date": "2026-10-21T14:00:00.000", "RA": "+07:29:30.76615", "DEC": "+23:38:10.3946",
         "Dobs": 2.3395, "VMag": 8.36},
    ]
}


def test_parse_converts_sexagesimal_to_decimal():
    """「+07:29:26.56」= 7.4907 小时；赤纬的负号要作用到整串。"""
    rows = parse(_PAYLOAD)
    assert rows[0]["ra_hours"] == pytest.approx(7.49071, abs=1e-4)
    assert rows[0]["dec_degrees"] == pytest.approx(23.63381, abs=1e-4)
    assert rows[0]["vmag"] == pytest.approx(8.37)


def test_negative_declination_keeps_sign():
    payload = {"data": [{"Date": "2026-10-21T12:00:00", "RA": "+01:22:15.31",
                         "DEC": "-03:58:50.6494", "Dobs": 1.5, "VMag": 6.58}]}
    assert parse(payload)[0]["dec_degrees"] == pytest.approx(-3.98074, abs=1e-4)


def test_parse_skips_broken_rows():
    payload = {"data": [{"Date": "x", "RA": "+0", "DEC": "y", "Dobs": 1, "VMag": 1}, _PAYLOAD["data"][0]]}
    assert len(parse(payload)) == 1


def test_query_raises_when_service_fails(monkeypatch):
    def _boom(*args, **kwargs):
        raise OSError("timeout")

    monkeypatch.setattr(sky_smallbody.httpx, "get", _boom)
    with pytest.raises(SmallBodyUnavailable):
        query("Ceres", "Asteroid", datetime(2026, 10, 21, tzinfo=timezone.utc), 3, "2h")


def test_query_raises_on_empty_payload(monkeypatch):
    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": []}

    monkeypatch.setattr(sky_smallbody.httpx, "get", lambda *a, **k: _Resp())
    with pytest.raises(SmallBodyUnavailable):
        query("Ceres", "Asteroid", datetime(2026, 10, 21, tzinfo=timezone.utc), 3, "2h")


def test_resolver_marks_small_bodies_with_type():
    """小行星/彗星不是恒星，靠目录里的查询参数走历表。"""
    ceres = resolve("谷神星")
    assert ceres.kind == "smallbody" and ceres.canonical == "Ceres"
    halley = resolve("哈雷彗星")
    assert halley.body_type == "Comet"


@pytest.fixture
def frozen(monkeypatch):
    """冻结时钟 + 桩掉日落，让观测输出可断言。"""
    import starforge.sources.astronomy as A

    class _FixedNow(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 21, 12, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(A, "datetime", _FixedNow)
    monkeypatch.setattr(A, "_sun_times", lambda lat, lon, tz=None: (None, 8 * 3600))
    return A


def _rows(dec: float, count: int = 7):
    from datetime import timedelta

    start = datetime(2026, 10, 21, 12, 0, tzinfo=timezone.utc)
    return [{"time": start + timedelta(hours=2 * i), "ra_hours": 0.5, "dec_degrees": dec,
             "distance_au": 2.34, "vmag": 8.4} for i in range(count)]


def test_plan_reports_magnitude_and_distance(frozen, monkeypatch):
    """小行星要给星等与距离 —— 决定「用什么看」。"""
    monkeypatch.setattr(sky_smallbody, "query", lambda *a, **k: _rows(dec=80.0))
    out = plan_observation("谷神星", "北京")
    assert "星等：8.4 等" in out and "天文单位" in out, out
    assert "高度角" in out, out


def test_plan_says_unobservable_when_too_faint(frozen, monkeypatch):
    """28 等的彗星不能建议用户架望远镜去看。"""
    rows = _rows(dec=80.0)
    for row in rows:
        row["vmag"] = 28.2
    monkeypatch.setattr(sky_smallbody, "query", lambda *a, **k: rows)
    assert "业余设备基本看不到" in plan_observation("哈雷彗星", "北京")


def test_plan_says_invisible_when_below_horizon(frozen, monkeypatch):
    """永远在地平线下的位置要明说看不到。"""
    monkeypatch.setattr(sky_smallbody, "query", lambda *a, **k: _rows(dec=-80.0))
    assert "暂时看不到" in plan_observation("谷神星", "北京")


def test_plan_survives_service_outage(frozen, monkeypatch):
    """历表服务挂了要给人话，不是把异常抛给模型。"""

    def _fail(*args, **kwargs):
        raise SmallBodyUnavailable("timeout")

    monkeypatch.setattr(sky_smallbody, "query", _fail)
    with pytest.raises(ValueError) as exc:
        plan_observation("谷神星", "北京")
    assert "取不到" in str(exc.value)
