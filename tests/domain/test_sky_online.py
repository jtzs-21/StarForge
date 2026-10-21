"""在线兜底的行为（全部桩掉网络，离线）。"""

import pytest

from starforge.core import cache as cache_mod
from starforge.sources import sky_online, sky_resolver
from starforge.sources.sky_resolver import UnknownTargetError, resolve

_HIT = {"canonical": "V* T CrB", "ra": 239.88, "dec": 25.92, "otype": "V*"}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    """每个用例清空解析缓存、负缓存，并把别名库换成内存字典。"""
    stored: dict[str, dict] = {}
    resolve.cache_clear()
    sky_resolver._misses.clear()
    monkeypatch.setattr(cache_mod, "cache_get", lambda key: stored.get(key))
    monkeypatch.setattr(cache_mod, "cache_set", lambda key, value, ttl: stored.update({key: value}))
    yield stored
    resolve.cache_clear()
    sky_resolver._misses.clear()


def test_online_hit_is_used_when_catalog_misses(monkeypatch):
    """目录里没有的天体，在线查到就用它。"""
    monkeypatch.setattr(sky_online, "lookup", lambda name: _HIT)
    target = resolve("T CrB")
    assert target.canonical == "V* T CrB"
    assert target.source == "simbad"
    assert target.ra == pytest.approx(239.88)


def test_online_result_is_written_back_as_alias(monkeypatch, clean):
    """在线查到的结果要沉淀，下次不必再查。"""
    monkeypatch.setattr(sky_online, "lookup", lambda name: _HIT)
    resolve("T CrB")
    assert "sky:alias:tcrb" in clean, clean


def test_alias_store_is_consulted_before_network(monkeypatch):
    """别名库命中时不应再打网络。"""

    def _boom(name):
        raise AssertionError("别名库已命中，不该再查在线")

    monkeypatch.setattr(sky_online, "lookup", _boom)
    monkeypatch.setattr(cache_mod, "cache_get", lambda key: {
        "kind": "star", "query": "T CrB", "canonical": "V* T CrB", "label": "V* T CrB",
        "detail": "SIMBAD", "ra": 239.88, "dec": 25.92, "pmra": None, "pmdec": None,
        "vmag": None, "hip": None, "source": "simbad",
    })
    assert resolve("T CrB").canonical == "V* T CrB"


def test_unreachable_service_degrades_to_unknown_target(monkeypatch):
    """在线服务挂了，仍然抛「不认识」，而不是把网络异常透出去。"""

    def _fail(name):
        raise sky_online.LookupUnavailable("timeout")

    monkeypatch.setattr(sky_online, "lookup", _fail)
    with pytest.raises(UnknownTargetError):
        resolve("T CrB")


def test_miss_is_negatively_cached(monkeypatch):
    """查无此项的写法短时间内不再打网络。"""
    calls = []

    def _miss(name):
        calls.append(name)
        return None

    monkeypatch.setattr(sky_online, "lookup", _miss)
    for _ in range(2):
        with pytest.raises(UnknownTargetError):
            resolve("T CrB")
    assert len(calls) == 1, "负缓存没生效"


def test_network_failure_is_not_negatively_cached(monkeypatch):
    """服务不可达不算「没这个天体」，下一次仍要重试。"""
    calls = []

    def _fail(name):
        calls.append(name)
        raise sky_online.LookupUnavailable("timeout")

    monkeypatch.setattr(sky_online, "lookup", _fail)
    for _ in range(2):
        with pytest.raises(UnknownTargetError):
            resolve("T CrB")
    assert len(calls) == 2
