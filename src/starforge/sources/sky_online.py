"""在线兜底：SIMBAD TAP 按名字查坐标，只在本地目录未命中时调用。"""

import logging
import re

import httpx

logger = logging.getLogger("starforge")

_ENDPOINT = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
_TIMEOUT = httpx.Timeout(5.0, connect=3.0)
_ADQL = (
    "SELECT TOP 5 b.main_id, b.ra, b.dec, b.otype_txt "
    "FROM basic AS b JOIN ident AS i ON i.oidref = b.oid "
    "WHERE i.id IN ({names})"
)
_PREFIXED = re.compile(r"^(m|ngc|ic|c|hip|hd)(\d+)$", re.IGNORECASE)


class LookupUnavailable(RuntimeError):
    """在线服务不可达（超时 / HTTP 错误），与「确实没有这个天体」区分开。"""


def _candidates(name: str) -> list[str]:
    """同一次请求里试几种写法：原样、大写、编号补空格。"""
    raw = " ".join(name.split())
    out = [raw, raw.upper()]
    match = _PREFIXED.match(raw.replace(" ", ""))
    if match:
        out.append(f"{match.group(1).upper()} {match.group(2)}")
    return list(dict.fromkeys(x for x in out if x))


def lookup(name: str) -> dict | None:
    """查 SIMBAD；命中返回 {canonical, ra, dec, otype}，查无此项返回 None。"""
    names = ",".join("'" + c.replace("'", "''") + "'" for c in _candidates(name))
    try:
        resp = httpx.post(
            _ENDPOINT,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": _ADQL.format(names=names)},
            timeout=_TIMEOUT,
            headers={"User-Agent": "StarForge Observation"},
        )
        resp.raise_for_status()
        rows = resp.json().get("data") or []
    except Exception as exc:
        logger.warning("SIMBAD 查名失败（%s）: %s", name, exc)
        raise LookupUnavailable(str(exc)) from exc

    if not rows:
        return None
    main_id, ra, dec, otype = rows[0][:4]
    if ra is None or dec is None:
        return None
    return {
        "canonical": " ".join(str(main_id).split()),
        "ra": float(ra),
        "dec": float(dec),
        "otype": otype,
    }
