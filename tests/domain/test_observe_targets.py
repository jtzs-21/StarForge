"""观测计划的目标覆盖与两处输出缺陷（离线：冻结时钟 + 桩掉日落查询）。"""

from datetime import datetime, timezone

import pytest

from starforge.core.cache import cache_set
from starforge.sources import sky_online, sky_resolver
from starforge.sources.astronomy import plan_observation
from starforge.sources.sky_catalog import SkyCatalog
from starforge.sources.sky_resolver import Target, UnknownTargetError
from starforge.tools import observe_tools
from starforge.tools.contract import is_failure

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


def test_observe_tool_resolves_once_and_shares_plan_across_aliases(frozen, monkeypatch, redis_cache):
    redis, _ = redis_cache
    calls = []

    def resolve_alias(name):
        calls.append(name)
        return Target("star", name, "Fixture Star", "Fixture Star", "", ra=81.3, dec=6.35)

    monkeypatch.setattr(observe_tools, "resolve", resolve_alias)
    monkeypatch.setattr(frozen, "resolve", resolve_alias)

    out = observe_tools.observe_sky.invoke({"target": "fixture alias"})
    assert "观测目标：Fixture Star" in out
    assert calls == ["fixture alias"]
    assert redis.set_calls == [("obs:Fixture Star:北京", 3600)]

    assert observe_tools.observe_sky.invoke({"target": "another alias"}) == out
    assert calls == ["fixture alias", "another alias"]
    assert redis.set_calls == [("obs:Fixture Star:北京", 3600)]


def test_observe_tool_retries_transient_lookup_on_next_invocation(frozen, monkeypatch, redis_cache, tmp_path):
    redis, _ = redis_cache
    (tmp_path / "stars.jsonl").touch()
    (tmp_path / "dso.jsonl").touch()
    (tmp_path / "solar.json").write_text('{"bodies": []}', encoding="utf-8")
    catalog = SkyCatalog(tmp_path)
    monkeypatch.setattr(sky_resolver, "get_catalog", lambda: catalog)
    monkeypatch.setattr(sky_resolver, "_misses", {})
    calls = []

    def unavailable(name):
        calls.append(name)
        raise sky_online.LookupUnavailable("synthetic timeout")

    monkeypatch.setattr(sky_online, "lookup", unavailable)
    args = {"target": "Fixture Survey 123", "location": "北京"}
    out = observe_tools.observe_sky.invoke(args)
    assert is_failure(out) and "不认识「Fixture Survey 123」" in out
    assert calls == ["Fixture Survey 123"]
    assert not redis.set_calls

    def recovered(name):
        calls.append(name)
        return {"canonical": "Fixture Recovered", "ra": 81.3, "dec": 6.35, "otype": "*"}

    monkeypatch.setattr(sky_online, "lookup", recovered)
    try:
        out = observe_tools.observe_sky.invoke(args)
        assert "观测目标：Fixture Recovered" in out
        assert calls == ["Fixture Survey 123", "Fixture Survey 123"]
        assert redis.set_calls[-1] == ("obs:Fixture Recovered:北京", 3600)
    finally:
        sky_resolver.resolve.cache_clear()


def test_observe_tool_preserves_raw_query_cache_fallback(monkeypatch, redis_cache):
    def unresolved(name):
        raise UnknownTargetError(name)

    monkeypatch.setattr(observe_tools, "resolve", unresolved)
    cache_set("obs:fixture alias:北京", "cached observation", ttl=3600)

    assert observe_tools.observe_sky.invoke({"target": "fixture alias"}) == "cached observation"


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
