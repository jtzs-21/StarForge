"""观星计算（离线：Skyfield 本地星历 + 桩掉日落查询，不联网）。

观星计划的输出是**看起来合理但可能错**的数字，用户会照着它出门看星星。
所以这里两条都钉死：月照比例、可见时长。
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402
from skyfield.almanac import fraction_illuminated, moon_phase  # noqa: E402

from starforge.astronomy import (  # noqa: E402
    _MOON_PHASES, _eph, _moon_phase_text, _ts, _visible_run, plan_observation,
)


def _frac(y, m, d):
    return fraction_illuminated(_eph, "moon", _ts.from_datetime(datetime(y, m, d, tzinfo=timezone.utc)))


# 固定时钟：2026-02-02 12:00 UTC（北京 20:00）。选这个时刻是因为实测从北京看
# 木星此时可见 0~9 小时（第 10 小时落到地平线下），土星只可见 0~1 小时 ——
# 于是"可见时长"在旧算法（报到窗口结束=12 小时）与新算法下有可区分的差异。
_FIXED_NOW = datetime(2026, 2, 2, 12, 0, tzinfo=timezone.utc)


class _FixedNow(datetime):
    @classmethod
    def now(cls, tz=None):
        return _FIXED_NOW


@pytest.fixture
def frozen(monkeypatch):
    """冻结时钟 + 桩掉日落查询（不联网），让 plan_observation 可对具体夜晚断言。"""
    import starforge.astronomy as A

    monkeypatch.setattr(A, "datetime", _FixedNow)
    monkeypatch.setattr(A, "_fetch_sunset", lambda lat, lon: (None, 0))
    return A


# ── 月照比例：用真实值，不是相位角 ─────────────────────────────────────────

def test_full_moon_reports_full_and_bright(frozen):
    """满月必须报「满月」+ 月照接近 100%。

    回归的是这个 bug：原先用 moon_phase().degrees/360 当比例，
    2026-02-02 真实月照 1.000，却被算成 0.503 → 标签「弦月（月光中等）」、
    显示「月照 50%」。用户会在满月夜以为月光只是"中等"。
    """
    assert _frac(2026, 2, 2) > 0.97, "这天不是满月，测试前提失效了"
    out = plan_observation("木星", "北京")
    assert "满月" in out and "强烈" in out, f"满月的月光提示不对:\n{out}"
    assert "月照 100%" in out, f"月照比例不对（应为 100%）:\n{out}"


def test_near_new_moon_is_not_labelled_bright(frozen):
    """接近新月的日子**绝不能**报"月光强烈"——那是本月最暗的观测夜。

    原先 2026-01-17（真实月照 0.034）被标成「满月前后（月光强烈，暗天体难以观测）」，
    等于劝用户在本月最好的夜里别出门。
    """
    assert _frac(2026, 1, 17) < 0.1, "这天不是新月，测试前提失效了"
    import starforge.astronomy as A
    from datetime import timezone as tz

    class _NewMoon(datetime):
        @classmethod
        def now(cls, tz_=None):
            return datetime(2026, 1, 17, 12, 0, tzinfo=tz.utc)

    original = A.datetime
    A.datetime = _NewMoon
    try:
        out = plan_observation("木星", "北京")
    finally:
        A.datetime = original
    assert "强烈" not in out and "满月" not in out, f"新月夜被报成月光强:\n{out}"


def test_would_have_failed_with_the_old_formula():
    """把旧写法（相位角/360）喂进标签表，必然给出错误的"满月"结论。

    这条测试的作用是**证明这个 bug 真的存在过**：同样的日期、同样的标签表，
    只差"比例怎么算"，结论就从"满月"变成"弦月"。
    """
    t = _ts.from_datetime(datetime(2026, 2, 2, tzinfo=timezone.utc))
    old = moon_phase(_eph, t).degrees / 360.0
    assert "满月" not in _moon_phase_text(old), "旧算法竟也能得出满月？那这个 bug 就不成立"


def test_labels_are_monotonic_in_illumination():
    """标签必须随月照单调变亮 —— 否则同一张表会在某个区间倒挂。"""
    order = [_moon_phase_text(0.01), _moon_phase_text(0.2), _moon_phase_text(0.5),
             _moon_phase_text(0.8), _moon_phase_text(1.0)]
    assert order[0].startswith("新月")
    assert order[-1].startswith("满月")
    assert len(set(order)) == 5, f"区间有重复标签: {order}"


def test_phase_table_covers_full_range_and_ends_at_one():
    """最后一段必须覆盖到 1.0（fraction_illuminated 的最大值）。"""
    assert _MOON_PHASES[-1][0] > 1.0


# ── 可见时长：连续可见，不是"到窗口结束" ───────────────────────────────────

def _rows(alts):
    """构造 (小时, 高度角, 方位角) 采样行。"""
    return [(i, a, 180.0) for i, a in enumerate(alts)]


def test_visible_run_stops_when_target_sets():
    """目标中途落下时，可见区间必须止于落下那一刻。

    回归的是：原先用 hours_ahead - visible_since（到窗口结束），
    凌晨升起、5 点落下的目标在 12 小时窗口里被报成"可见约 10 小时"。
    """
    rows = _rows([-5, 2, 8, 3, -1, -4, 1])
    assert _visible_run(rows, 1) == (1, 3)


def test_visible_run_to_window_end():
    """一直到窗口末尾都可见 → 区间到末尾（调用方据此标"≥"）。"""
    rows = _rows([-5, 2, 8, 3])
    assert _visible_run(rows, 1) == (1, 3)


def test_visible_run_single_sample():
    """只在一个采样点可见 → start == end，调用方报"不足 1 小时"。"""
    rows = _rows([-5, 2, -1])
    assert _visible_run(rows, 1) == (1, 1)


def test_visible_run_ignores_altitude_zero():
    """高度角恰好 0（在地平线上）不算可见 —— 与主循环 alt.degrees > 0 一致。"""
    rows = _rows([-5, 2, 0.0, 3])
    assert _visible_run(rows, 1) == (1, 1)


# ── 端到端：不联网也能出计划 ───────────────────────────────────────────────

def test_plan_reports_contiguous_visible_hours_not_window_end(frozen):
    """可见时长报"连续可见"的小时数，不是"到窗口结束"。

    固定时刻下实测：从北京看，木星可见 0~9 小时（第 10 小时落到地平线下）。
    新算法应报"约 9 小时"；旧算法用 hours_ahead - visible_since = 12 - 0 报"约 12 小时"。
    这条断言对两种算法给出不同结果，所以它真的钉住了修复。
    """
    out = plan_observation("木星", "北京", hours_ahead=12)
    assert "可见时长：约 9 小时" in out, f"可见时长应止于落下那一刻:\n{out}"
    assert "之后落下" in out, f"中途落下的目标应说明会落下:\n{out}"


def test_plan_reports_short_window_for_saturn(frozen):
    """土星在同一时刻只可见 0~1 小时 —— 旧算法会报成 12 小时。"""
    out = plan_observation("土星", "北京", hours_ahead=12)
    assert "可见时长：约 1 小时" in out, f"土星的可见时长不对:\n{out}"


def test_plan_says_ge_when_still_up_at_window_end(frozen):
    """窗口结束时目标仍在地平线上 → 只能报下界（"≥ N 小时"），不能当成总时长。"""
    out = plan_observation("月亮", "北京", hours_ahead=12)
    # 实测月亮在 12 小时窗口末尾（高度角 0.7°）仍在可见范围
    assert "可见时长：≥" in out, f"仍在可见范围时应报下界:\n{out}"


def test_unknown_target_raises_friendly_error(frozen):
    try:
        plan_observation("不存在星", "北京")
        raise AssertionError("未知天体应当抛 ValueError")
    except ValueError as exc:
        assert "不认识" in str(exc)
