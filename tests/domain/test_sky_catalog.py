"""内置目录的数据完整性与索引（离线）。"""

from starforge.sources.sky_catalog import get_catalog


def test_every_entry_has_valid_coordinates():
    """所有条目坐标必须落在合法范围 —— 深空目录曾整批把 RA 写成负数。"""
    catalog = get_catalog()
    for entry in catalog.stars + catalog.dsos:
        assert 0 <= entry["ra"] < 360, entry
        assert -90 <= entry["dec"] <= 90, entry


def test_dso_ra_is_wrapped_to_east_longitude():
    """色环星云 RA 应在 283° 附近；写成 -76.6° 说明经度没有归一化。"""
    catalog = get_catalog()
    m57 = next(e for e in catalog.dsos if e["id"] == "M57")
    assert 280 < m57["ra"] < 286, m57["ra"]


def test_star_and_dso_aliases_are_non_empty():
    """每个条目至少有一个可命中的写法。"""
    catalog = get_catalog()
    for entry in catalog.stars + catalog.dsos:
        assert entry["aliases"], entry
        assert all(isinstance(a, str) and a for a in entry["aliases"])


def test_colloquial_alias_table_points_at_existing_dso():
    """俗称表里的 id 必须都能在目录里找到，否则接线错了也不报错。"""
    catalog = get_catalog()
    assert catalog.find("指环星云")[0]["id"] == "M57"
    assert catalog.find("仙女座大星系")[0]["id"] == "M31"


def test_catalog_covers_visible_sky():
    """兜底门槛：肉眼可见星 + Messier 都在。"""
    catalog = get_catalog()
    assert len(catalog.stars) > 8000
    assert len(catalog.dsos) >= 110
