"""小行星与彗星：向 IMCCE Miriade 取历表，拿赤经赤纬 / 距离 / 星等。"""

import logging
from datetime import datetime, timezone

import httpx

logger = logging.getLogger("starforge")

_ENDPOINT = "https://ssp.imcce.fr/webservices/miriade/api/ephemcc.php"
_TIMEOUT = httpx.Timeout(15.0, connect=8.0)


class SmallBodyUnavailable(RuntimeError):
    """历表服务不可达，或该天体不在库里。"""


def _sexagesimal(value: str, scale: float) -> float:
    """「+07:29:26.5」→ 十进制；scale 是每单位折算的度数（时=15，度=1）。"""
    sign = -1.0 if value.startswith("-") else 1.0
    parts = value.lstrip("+-").split(":")
    number = float(parts[0]) + float(parts[1]) / 60 + float(parts[2]) / 3600
    return sign * number * scale


def parse(payload: dict) -> list[dict]:
    """Miriade JSON → 采样列表（时间 / 赤经赤纬 / 距离 / 星等）。"""
    rows = []
    for item in payload.get("data") or []:
        try:
            rows.append({
                "time": datetime.fromisoformat(item["Date"]).replace(tzinfo=timezone.utc),
                "ra_hours": _sexagesimal(item["RA"], 1.0),
                "dec_degrees": _sexagesimal(item["DEC"], 1.0),
                "distance_au": float(item["Dobs"]),
                "vmag": float(item["VMag"]),
            })
        except (KeyError, ValueError, IndexError):
            continue
    return rows


def query(name: str, body_type: str, start: datetime, count: int, step: str) -> list[dict]:
    """取一串历表采样；服务异常或查无此天体都抛 SmallBodyUnavailable。"""
    params = {
        "-name": name,
        "-type": body_type,
        "-ep": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "-nbd": str(count),
        "-step": step,
        "-mime": "json",
        "-tcoor": "1",
        "-observer": "500",
    }
    try:
        resp = httpx.get(_ENDPOINT, params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning("Miriade 历表失败（%s）: %s", name, exc)
        raise SmallBodyUnavailable(f"取不到 {name} 的历表：{exc}") from exc

    rows = parse(payload)
    if not rows:
        raise SmallBodyUnavailable(f"历表服务没有返回 {name} 的数据")
    return rows
