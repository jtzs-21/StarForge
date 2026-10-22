"""把用户写的天体名解析成可计算目标：目录精确查表 → 去后缀 → 前缀 → 模糊。"""

import time
import threading
from dataclasses import asdict, dataclass
from functools import lru_cache

from starforge.sources.sky_catalog import SkyCatalog, get_catalog, label_of
from starforge.sources.sky_names import normalize, strip_star_suffix

FUZZY_CUTOFF = 88
MAX_CANDIDATES = 6

_ALIAS_PREFIX = "sky:alias:"
_ALIAS_TTL = 30 * 24 * 3600
_MISS_TTL = 300.0
_misses: dict[str, float] = {}
_miss_lock = threading.Lock()
_MAX_MISSES = 512

_HINT = (
    "支持中文星名（天狼星）、星官名（参宿五）、深空天体（M42、仙女座星系）和太阳系天体（木星、月亮）；"
    "也可用拉丁名或编号：Sirius / HIP 32349 / α Ori"
)


class UnknownTargetError(ValueError):
    """名字查不到或存在歧义；消息里带候选与建议写法，供模型直接改写重试。"""


@dataclass(frozen=True)
class Target:
    """解析结果：足够喂给 Skyfield 的坐标 + 给人看的称呼。"""

    kind: str
    query: str
    canonical: str
    label: str
    detail: str
    ra: float | None = None   # 赤经
    dec: float | None = None  # 赤纬
    pmra: float | None = None
    pmdec: float | None = None
    vmag: float | None = None  # 视星等
    hip: int | None = None
    source: str = "catalog"
    body_type: str | None = None


def _make(entry: dict, query: str, source: str) -> Target:
    """目录条目 → Target。"""
    label = label_of(entry)
    if entry["kind"] == "star":
        parts = [p for p in (entry.get("iau"), f"HIP {entry['hip']}" if entry.get("hip") else None) if p]
        detail = " · ".join(parts)
        canonical = entry.get("iau") or f"HIP {entry['hip']}"
    elif entry["kind"] == "smallbody":
        detail = "小行星" if entry["body_type"] == "Asteroid" else "彗星"
        canonical = entry["name"]
    elif entry["kind"] == "dso":
        detail = entry.get("desig") or ""
        if entry.get("alt"):
            detail = f"{detail} · {entry['alt']}".strip(" ·")
        canonical = entry["id"]
    else:
        detail = ""
        canonical = entry["canonical"]
    return Target(
        kind=entry["kind"],
        query=query,
        canonical=canonical,
        label=label,
        detail=detail,
        ra=entry.get("ra"),
        dec=entry.get("dec"),
        pmra=entry.get("pmra"),
        pmdec=entry.get("pmdec"),
        vmag=entry.get("vmag"),
        hip=entry.get("hip"),
        source=source,
        body_type=entry.get("body_type"),
    )


def _ambiguous(query: str, entries: list[dict]) -> UnknownTargetError:
    """把多个候选整理成一句反问。"""
    names = [label_of(e) for e in entries[:MAX_CANDIDATES]]
    more = "" if len(entries) <= MAX_CANDIDATES else f" 等 {len(entries)} 个"
    return UnknownTargetError(
        f"「{query}」不够具体，可能指：{'、'.join(names)}{more}。请说完整名称，或改用拉丁名/编号"
    )


def _first_match(catalog: SkyCatalog, key: str, query: str, source: str) -> Target | None:
    """精确命中；歧义时抛错。"""
    hits = catalog.find(key)
    if len(hits) == 1:
        return _make(hits[0], query, source)
    if len(hits) > 1:
        raise _ambiguous(query, hits)
    return None


def _variants(key: str) -> list[str]:
    """同一写法的几种归一形式：原样、去掉结尾「星」、拼音输入去掉结尾 xing。"""
    out = [key, strip_star_suffix(key)]
    if key.isascii() and key.endswith("xing") and len(key) > 5:
        out.append(key[:-4])
    return list(dict.fromkeys(k for k in out if k))


def _fuzzy_entries(catalog: SkyCatalog, key: str) -> list[dict]:
    """模糊命中，只保留与最高分接近的候选；短于 3 字的别名不参与。"""
    from rapidfuzz import fuzz, process

    keys = catalog.fuzzy_keys
    hits = process.extract(key, keys, scorer=fuzz.ratio, limit=12, score_cutoff=FUZZY_CUTOFF)
    if not hits:
        return []
    top = hits[0][1]
    kept: list[dict] = []
    for alias, score, _idx in hits:
        if score < top - 3:
            continue
        for entry in catalog.find(alias):
            if entry not in kept:
                kept.append(entry)
    return kept


def _satellite_target(query: str, key: str) -> Target | None:
    """人造卫星不在星表里，按 NORAD 编号单独识别。"""
    from starforge.sources import sky_satellite

    catnr = sky_satellite.catnr_of(query) or sky_satellite.catnr_of(key)
    if catnr is None:
        return None
    return Target(
        kind="satellite",
        query=query,
        canonical=str(catnr),
        label=sky_satellite.display_name(catnr),
        detail=f"NORAD {catnr}",
        source="satellite",
    )


def _from_alias(key: str) -> Target | None:
    """读 Redis 里的别名沉淀（上次在线查到并写回的结果）。"""
    from starforge.core.cache import cache_get

    data = cache_get(_ALIAS_PREFIX + key)
    if not data:
        return None
    try:
        return Target(**data)
    except TypeError:
        return None


def _remember_alias(key: str, target: Target) -> None:
    """把在线查到的结果写回别名库。"""
    from starforge.core.cache import cache_set

    cache_set(_ALIAS_PREFIX + key, asdict(target), _ALIAS_TTL)


def _recently_missed(key: str) -> bool:
    """负缓存：查无此项的写法短时间内不再打网络。"""
    with _miss_lock:
        stamp = _misses.get(key)
        if stamp is None:
            return False
        if time.monotonic() - stamp > _MISS_TTL:
            _misses.pop(key, None)
            return False
        return True


def _from_online(query: str, key: str) -> Target | None:
    """SIMBAD 兜底；服务不可达时静默跳过（不写负缓存）。"""
    from starforge.sources import sky_online

    try:
        hit = sky_online.lookup(query)
    except sky_online.LookupUnavailable:
        return None
    if hit is None:
        with _miss_lock:
            now = time.monotonic()
            for expired in [k for k, stamp in _misses.items() if now - stamp > _MISS_TTL]:
                del _misses[expired]
            if len(_misses) >= _MAX_MISSES and key not in _misses:
                del _misses[min(_misses, key=_misses.get)]
            _misses[key] = now
        return None

    otype = hit.get("otype") or ""
    target = Target(
        kind="star" if "*" in otype else "dso",
        query=query,
        canonical=hit["canonical"],
        label=hit["canonical"],
        detail="SIMBAD",
        ra=hit["ra"],
        dec=hit["dec"],
        source="simbad",
    )
    _remember_alias(key, target)
    return target


@lru_cache(maxsize=4096)
def resolve(name: str) -> Target:
    """天体名 → Target；查不到抛 UnknownTargetError。"""
    query = (name or "").strip()
    key = normalize(query)
    if not key:
        raise UnknownTargetError("天体名为空。" + _HINT)

    catalog = get_catalog()
    variants = _variants(key)
    for index, candidate_key in enumerate(variants):
        hit = _first_match(catalog, candidate_key, query, "catalog" if index == 0 else "catalog:suffix")
        if hit:
            return hit

    satellite = _satellite_target(query, key)
    if satellite:
        return satellite

    for candidate_key in variants:
        near = catalog.prefix(candidate_key)
        if len(near) == 1:
            return _make(near[0], query, "catalog:prefix")
        if len(near) > 1:
            raise _ambiguous(query, near)

    remembered = _from_alias(key)
    if remembered:
        return remembered

    matches = _fuzzy_entries(catalog, key)
    if len(matches) == 1:
        return _make(matches[0], query, "catalog:fuzzy")
    if len(matches) > 1:
        raise _ambiguous(query, matches)

    if not _recently_missed(key):
        online = _from_online(query, key)
        if online:
            return online

    raise UnknownTargetError(f"不认识「{query}」。" + _HINT)
