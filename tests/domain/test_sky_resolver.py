"""天体名解析（离线：只查内置目录，不触网）。"""

import pytest

from starforge.sources.sky_resolver import UnknownTargetError, resolve

# 覆盖四种入口：中文专名 / 星官俗称 / 拉丁与希腊 / 目录编号，外加拉丁名的拼写错误。
_CASES = [
    ("天狼星", "Sirius"),
    ("天狼", "Sirius"),
    ("参宿五", "Bellatrix"),
    ("北极星", "Polaris"),
    ("织女星", "Vega"),
    ("牛郎星", "Altair"),
    ("老人星", "Canopus"),
    ("α Ori", "Betelgeuse"),
    ("alpha ori", "Betelgeuse"),
    ("sirius", "Sirius"),
    ("HIP 32349", "Sirius"),
    ("Tianlangxing", "Sirius"),
    ("Sirus", "Sirius"),
    ("M42", "M42"),
    ("m 42", "M42"),
    ("NGC 1976", "M42"),
    ("仙女座星系", "M31"),
    ("猎户座大星云", "M42"),
    ("木星", "jupiter barycenter"),
    ("月亮", "moon"),
    ("太阳", "sun"),
]


@pytest.mark.parametrize("query,canonical", _CASES)
def test_resolves_to_expected_body(query, canonical):
    """常见写法都要落到达标的天体上。"""
    assert resolve(query).canonical == canonical, query


def test_star_suffix_needs_no_alias_entry():
    """「X星」与「X」必须同一目标 —— 俗称表不靠逐条硬编码。"""
    assert resolve("天狼星").hip == resolve("天狼").hip
    assert resolve("织女星").hip == resolve("织女").hip
    assert resolve("大角星").hip == resolve("大角").hip


def test_exact_match_wins_before_stripping_suffix():
    """「北极星」是 Polaris，不是「北极二 帝」（Kochab）—— 先去后缀会认错星。"""
    assert resolve("北极星").canonical == "Polaris"
    with pytest.raises(UnknownTargetError):
        resolve("北极")


def test_original_twelve_stars_still_resolve():
    """改造前硬编码支持的那 12 颗星，一颗都不能丢。"""
    names = ["天狼星", "织女星", "北极星", "参宿四", "参宿七", "大角星",
             "牛郎星", "心宿二", "角宿一", "北河三", "轩辕十四", "天津四"]
    assert all(resolve(n).hip for n in names)


def test_coordinates_are_icrs_j2000():
    """坐标必须落在合理范围，且天狼星的赤纬约为 -16.7°。"""
    sirius = resolve("天狼星")
    assert 0 <= sirius.ra < 360 and -90 <= sirius.dec <= 90
    assert -16.8 < sirius.dec < -16.6


def test_deep_sky_entries_carry_designation():
    """深空天体的回显要带 NGC 编号，用户才能拿去别的软件里搜。"""
    m42 = resolve("M42")
    assert m42.kind == "dso" and "NGC 1976" in m42.detail


def test_ambiguous_name_returns_candidates_instead_of_guessing():
    """「参宿」有几十个目标，必须反问，不能随便挑一个。"""
    with pytest.raises(UnknownTargetError) as exc:
        resolve("参宿")
    message = str(exc.value)
    assert "参宿四" in message or "参宿五" in message
    assert "不够具体" in message


def test_unknown_name_reports_unrecognized_with_suggestion():
    """查不到时给的提示里要有「不认识」和可用的写法。"""
    with pytest.raises(UnknownTargetError) as exc:
        resolve("不存在的星")
    assert "不认识" in str(exc.value)
    assert "HIP" in str(exc.value)


def test_earth_is_resolvable():
    """地球能被解析（报错要在观测阶段给，而不是「不认识」）。"""
    assert resolve("地球").canonical == "earth"
