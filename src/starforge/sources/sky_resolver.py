"""把用户写的天体名解析成可计算目标：目录精确查表 → 去后缀 → 前缀 → 模糊。"""

from dataclasses import dataclass
from functools import lru_cache

from starforge.sources.sky_catalog import SkyCatalog, get_catalog, label_of
from starforge.sources.sky_names import normalize, strip_star_suffix

FUZZY_CUTOFF = 90
MAX_CANDIDATES = 6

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
    ra: float | None = None
    dec: float | None = None
    pmra: float | None = None
    pmdec: float | None = None
    vmag: float | None = None
    hip: int | None = None
    source: str = "catalog"


def _make(entry: dict, query: str, source: str) -> Target:
    """目录条目 → Target。"""
    label = label_of(entry)
    if entry["kind"] == "star":
        parts = [p for p in (entry.get("iau"), f"HIP {entry['hip']}" if entry.get("hip") else None) if p]
        detail = " · ".join(parts)
        canonical = entry.get("iau") or f"HIP {entry['hip']}"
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


def _fuzzy_entries(catalog: SkyCatalog, key: str) -> list[dict]:
    """模糊命中，只保留与最高分接近的候选；短于 3 字的别名不参与。"""
    from rapidfuzz import fuzz, process

    keys = catalog.fuzzy_keys
    hits = process.extract(key, keys, scorer=fuzz.WRatio, limit=12, score_cutoff=FUZZY_CUTOFF)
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


@lru_cache(maxsize=4096)
def resolve(name: str) -> Target:
    """天体名 → Target；查不到抛 UnknownTargetError。"""
    query = (name or "").strip()
    key = normalize(query)
    if not key:
        raise UnknownTargetError("天体名为空。" + _HINT)

    catalog = get_catalog()
    hit = _first_match(catalog, key, query, "catalog")
    if hit:
        return hit

    bare = strip_star_suffix(key)
    if bare != key:
        hit = _first_match(catalog, bare, query, "catalog:suffix")
        if hit:
            return hit

    for candidate_key in dict.fromkeys((key, bare)):
        near = catalog.prefix(candidate_key)
        if len(near) == 1:
            return _make(near[0], query, "catalog:prefix")
        if len(near) > 1:
            raise _ambiguous(query, near)

    matches = _fuzzy_entries(catalog, key)
    if len(matches) == 1:
        return _make(matches[0], query, "catalog:fuzzy")
    if len(matches) > 1:
        raise _ambiguous(query, matches)

    raise UnknownTargetError(f"不认识「{query}」。" + _HINT)
