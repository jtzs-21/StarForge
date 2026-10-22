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


def neo_browse(limit: int = 5) -> str:
    """获取近地天体目录数据，不代表当天接近地球的天体清单。"""
    data = _get_json("/neo/rest/v1/neo/browse", {
        "api_key": settings.nasa_api_key, "page": 0, "size": limit,
    })
    lines = []
    for neo in data["near_earth_objects"]:
        lines.append(
            f"- {neo['name']}：直径约 {neo['estimated_diameter']['meters']['estimated_diameter_max']:.0f} 米，"
            f"危险？{'是' if neo['is_potentially_hazardous_asteroid'] else '否'}"
        )
    return "\n".join(lines)
