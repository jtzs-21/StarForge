"""NASA 数据请求、响应校验与文本格式化。"""

from datetime import date as Date
from functools import lru_cache
from typing import Literal
from urllib.parse import unquote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError, field_validator

from starforge.config import settings


class _ApodData(BaseModel):
    """APOD 必需字段，兼容图片和视频资源。"""

    model_config = ConfigDict(str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=500)
    date: Date
    explanation: str = Field(min_length=1)
    media_type: Literal["image", "video", "other"]
    url: HttpUrl

    @field_validator("date", mode="before")
    @classmethod
    def calendar_date(cls, value) -> Date:
        if not isinstance(value, str):
            raise ValueError("APOD 日期必须是字符串")
        parsed = Date.fromisoformat(value)
        if parsed.isoformat() != value or parsed < Date(1995, 6, 16):
            raise ValueError("APOD 日期无效")
        return parsed

    @field_validator("url")
    @classmethod
    def public_link(cls, value: HttpUrl) -> HttpUrl:
        if value.username or value.password:
            raise ValueError("媒体链接不得包含凭据")
        return value


_SITE_TITLES = {"nasa science", "science@nasa"}
_PLACEHOLDER_FILES = {
    "nasa-logo.svg", "nasa-logo.png", "nasa-logo@2x.png",
    "nasa-logo-web-rgb.svg", "nasa-logo-web-rgb.png", "nasa-insignia.svg",
}


def _validate_apod_content(item: _ApodData) -> None:
    """拒绝已知站点标题、APOD 页面模板和 NASA 站点 logo 占位。"""
    title = " ".join(item.title.split()).casefold()
    explanation = " ".join(item.explanation.split()).casefold()
    media = urlsplit(str(item.url))
    filename = unquote(media.path).rsplit("/", 1)[-1].casefold()
    nasa_host = media.hostname in {"nasa.gov", "www.nasa.gov", "science.nasa.gov"}
    if (title in _SITE_TITLES or explanation.startswith("discover the cosmos!")
            or (nasa_host and filename in _PLACEHOLDER_FILES)):
        raise ValueError("NASA APOD 返回疑似站点模板或占位内容，无法核实该日期的天文资料")


@lru_cache(maxsize=1)
def _client() -> httpx.Client:
    """复用不继承环境代理的 NASA HTTP 连接池。"""
    return httpx.Client(trust_env=False, timeout=httpx.Timeout(20.0, connect=5.0))


def close_client() -> None:
    """关闭已创建的 NASA 连接池，不在关闭阶段初始化客户端。"""
    if _client.cache_info().currsize:
        try:
            _client().close()
        finally:
            _client.cache_clear()


def _get_json(path: str, params: dict):
    """请求固定 NASA 接口，失败消息不包含密钥和响应正文。"""
    try:
        resp = _client().get("https://api.nasa.gov" + path, params=params)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"NASA 接口返回 HTTP {exc.response.status_code}") from None
    except httpx.RequestError:
        raise RuntimeError("NASA 接口连接失败或超时") from None
    try:
        return resp.json()
    except ValueError:
        raise ValueError("NASA 接口未返回有效 JSON") from None


def apod(date: str = "") -> str:
    """获取并校验 APOD，返回标题、日期、说明、媒体及原始来源链接。"""
    params = {"api_key": settings.nasa_api_key}
    if date:
        try:
            requested = Date.fromisoformat(date)
            if requested.isoformat() != date or requested < Date(1995, 6, 16):
                raise ValueError
        except ValueError:
            raise ValueError("APOD 日期须为 YYYY-MM-DD，且不早于 1995-06-16") from None
        params["date"] = date
    data = _get_json("/planetary/apod", params)
    try:
        item = _ApodData.model_validate(data)
    except ValidationError:
        raise ValueError("NASA APOD 返回数据不完整或格式无效") from None
    if date and item.date.isoformat() != date:
        raise ValueError("NASA APOD 返回日期与请求日期不一致")
    _validate_apod_content(item)
    label = {"image": "图片", "video": "视频", "other": "媒体"}[item.media_type]
    source = f"https://apod.nasa.gov/apod/ap{item.date:%y%m%d}.html"
    return (
        f"标题：{item.title}\n"
        f"日期：{item.date.isoformat()}\n"
        f"说明：{item.explanation[:300]}\n"
        f"{label}：{item.url}\n"
        f"来源：{source}"
    )


class _NeoMeters(BaseModel):
    estimated_diameter_max: float = Field(ge=0, allow_inf_nan=False)


class _NeoDiameter(BaseModel):
    meters: _NeoMeters


class _NeoApproach(BaseModel):
    close_approach_date: Date
    miss_distance: dict[str, str | float] = Field(default_factory=dict)


class _NeoData(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1)
    estimated_diameter: _NeoDiameter
    is_potentially_hazardous_asteroid: bool = Field(strict=True)
    close_approach_data: list[_NeoApproach] = Field(default_factory=list)


def _neo_line(item: _NeoData) -> str:
    return (f"- {item.name}：直径上限约 {item.estimated_diameter.meters.estimated_diameter_max:.0f} 米，"
            f"潜在危险天体？{'是' if item.is_potentially_hazardous_asteroid else '否'}")


def neo_browse(limit: int = 5) -> str:
    """返回近地天体目录，不把目录条目当作当日接近事件。"""
    data = _get_json("/neo/rest/v1/neo/browse", {
        "api_key": settings.nasa_api_key, "page": 0, "size": limit,
    })
    try:
        if not isinstance(data, dict) or not isinstance(data.get("near_earth_objects"), list):
            raise ValueError
        items = [_NeoData.model_validate(item) for item in data["near_earth_objects"][:limit]]
    except (ValueError, TypeError):
        raise ValueError("NASA NEO 目录数据不完整或格式无效") from None
    return "\n".join(["近地天体目录（不代表今天接近地球）：", *map(_neo_line, items),
                       "来源：https://api.nasa.gov/neo/rest/v1/neo/browse"])


def neo_feed(start_date: str, end_date: str, limit: int = 5) -> str:
    """查询最多七个日历日的接近事件，标注日期并区分危险分类。"""
    try:
        start, end = Date.fromisoformat(start_date), Date.fromisoformat(end_date)
        if start.isoformat() != start_date or end.isoformat() != end_date or not 0 <= (end - start).days <= 6:
            raise ValueError
    except ValueError:
        raise ValueError("NEO 日期须为 YYYY-MM-DD，结束日不得早于开始日，最多查询七个日历日") from None
    data = _get_json("/neo/rest/v1/feed", {
        "api_key": settings.nasa_api_key, "start_date": start_date, "end_date": end_date,
    })
    lines = []
    try:
        if not isinstance(data, dict) or not isinstance(data.get("near_earth_objects"), dict):
            raise ValueError
        for day, values in sorted(data["near_earth_objects"].items()):
            if not start <= Date.fromisoformat(day) <= end or not isinstance(values, list):
                raise ValueError
            for value in values:
                item = _NeoData.model_validate(value)
                if not any(event.close_approach_date.isoformat() == day for event in item.close_approach_data):
                    raise ValueError
                if len(lines) < limit:
                    lines.append(f"{day} {_neo_line(item)}")
    except (ValueError, TypeError):
        raise ValueError("NASA NEO 接近事件数据不完整或日期不一致") from None
    return "\n".join([
        f"接近地球事件：{start_date} → {end_date}（UTC 日期）",
        *(lines or ["该日期范围没有返回接近事件。"]),
        "注意：潜在危险是轨道分类，不表示这次接近会发生撞击；清单按日期展示，并非风险排名。",
        f"来源：https://api.nasa.gov/neo/rest/v1/feed?start_date={start_date}&end_date={end_date}",
    ])
