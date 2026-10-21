"""观测计划的目标覆盖与两处输出缺陷（离线：冻结时钟 + 桩掉日落查询）。"""

from datetime import datetime, timezone

import pytest

from starforge.sources.astronomy import plan_observation

_FIXED_NOW = datetime(2026, 2, 2, 12, 0, tzinfo=timezone.utc)


class _FixedNow(datetime):
    @classmethod
    def now(cls, tz=None):
        return _FIXED_NOW


@pytest.fixture
def frozen(monkeypatch):
    """冻结时钟、桩掉日落（不联网），地点用预置城市不触地理编码。"""
    import starforge.sources.astronomy as A

    monkeypatch.setattr(A, "datetime", _FixedNow)
    monkeypatch.setattr(A, "_sun_times", lambda lat, lon, tz=None: (None, 0))
    return A


def test_star_outside_old_hardcoded_list(frozen):
    """改造前只有 12 颗星，参宿五必须能出计划而不是「不认识」。"""
    out = plan_observation("参宿五", "北京")
    assert "高度角" in out and "方向" in out, out
    assert "Bellatrix" in out and "HIP" in out, f"回显应带拉丁名与编号:\n{out}"


def test_deep_sky_target_produces_plan(frozen):
    """M42 这类深空天体要走同一条链路。"""
    out = plan_observation("M42", "北京")
    assert "高度角" in out, out
    assert "NGC 1976" in out, out


def test_earth_is_rejected_as_target(frozen):
    """从地球观测地球是零向量，必须在解析阶段拦掉而不是给出错误结论。"""
    with pytest.raises(ValueError) as exc:
        plan_observation("地球", "北京")
    assert "地球本身" in str(exc.value)


def test_no_best_time_claim_when_target_still_rising(frozen):
    """窗口末尾仍在上升时不能既说「最佳」又说「会越来越好」。"""
    out = plan_observation("织女星", "北京")
    assert "正在上升" in out, out
    assert "最佳观测时间：约 12 小时后" not in out, f"仍在上升却称最佳:\n{out}"
    assert "窗口之外" in out, out


def test_missing_sunset_does_not_lose_dark_filter(frozen, monkeypatch):
    """日落查不到也不能丢掉天黑过滤：黑夜判定走太阳高度，不依赖日落接口。"""
    import starforge.sources.astronomy as A

    monkeypatch.setattr(A, "_sun_times", lambda lat, lon, tz=None: (None, 8 * 3600))
    out = plan_observation("参宿五", "北京")
    assert "高度角" in out, out


def test_night_is_dark_even_if_next_sunset_is_tomorrow(frozen, monkeypatch):
    """已入夜时，_sun_times 返回的是明天日落；不能因此把今晚当成「天未黑」。"""
    import starforge.sources.astronomy as A
    from datetime import datetime, timezone

    tomorrow = datetime(2026, 2, 3, 9, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(A, "_sun_times", lambda lat, lon, tz=None: (tomorrow, 8 * 3600))
    out = plan_observation("木星", "北京")
    assert "高度角" in out, f"已入夜却判成天未黑:\n{out}"
    assert "天未黑" not in out, out


def test_daytime_is_not_reported_as_observable(frozen, monkeypatch):
    """白天天体在地平线上不等于可观测 —— 太阳高度为正时必须过滤掉。"""
    import starforge.sources.astronomy as A
    from datetime import datetime, timezone

    class _Noon(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 2, 2, 4, 0, tzinfo=timezone.utc)  # 北京 12:00

    monkeypatch.setattr(A, "datetime", _Noon)
    monkeypatch.setattr(A, "_sun_times", lambda lat, lon, tz=None: (None, 8 * 3600))
    out = plan_observation("太阳", "北京")
    assert "天未黑" in out, out
