import httpx

from starforge.config import settings


def apod(date: str = "") -> str:
    """获取 NASA 每日天文图片（APOD）的标题、说明和链接。"""
    params = {"api_key": settings.nasa_api_key}
    if date:
        params["date"] = date
    resp = httpx.get("https://api.nasa.gov/planetary/apod", params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    return (
        f"标题：{data['title']}\n"
        f"日期：{data['date']}\n"
        f"说明：{data['explanation'][:300]}\n"
        f"图片：{data['url']}"
    )


def neo_browse(limit: int = 5) -> str:
    """获取近地天体（小行星）数据。"""
    resp = httpx.get(
        "https://api.nasa.gov/neo/rest/v1/neo/browse",
        params={"api_key": settings.nasa_api_key, "page": 0, "size": limit},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    lines = []
    for neo in data["near_earth_objects"]:
        lines.append(
            f"- {neo['name']}：直径约 {neo['estimated_diameter']['meters']['estimated_diameter_max']:.0f} 米，"
            f"危险？{'是' if neo['is_potentially_hazardous_asteroid'] else '否'}"
        )
    return "\n".join(lines)
