"""NASA 数据请求、响应校验与文本格式化。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date as Date
from functools import lru_cache
import html as html_lib
import logging
import re
from typing import Literal
from urllib.parse import unquote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError, field_validator

from starforge.config import settings
from starforge.core.redact import redact
from starforge.tools.fetch import fetch_html, public_target

logger = logging.getLogger("starforge")
# 老站 apod.nasa.gov 现在整体 301 到 science.nasa.gov，mtu 镜像域名已无法解析；
# 页面解析对 WordPress 结构也不可靠，主后备改用同站的 image-article RSS。
_APOD_FEED = "https://science.nasa.gov/feed/?post_type=image-article"

_MONTH_INDEX = {
    name.lower(): index
    for index, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"), start=1)
}
_ITEM = re.compile(r"<item>(.*?)</item>", re.S)
_ITEM_LINK = re.compile(r"<link>(.*?)</link>", re.S)
_ITEM_TITLE = re.compile(r"<title>(.*?)</title>", re.S)
_ITEM_DESC = re.compile(r"<description>(.*?)</description>", re.S)
_ITEM_BODY = re.compile(r"<content:encoded>(.*?)</content:encoded>", re.S)
_ITEM_IMG = re.compile(r"<img[^>]+src=[\"']([^\"']+)[\"']", re.I)
_ITEM_FRAME = re.compile(r"<iframe[^>]+src=[\"']([^\"']+)[\"']", re.I)
_PARA = re.compile(r"<p[^>]*>(.*?)</p>", re.S | re.I)
# 正文里的说明段以「Explanation:」开头；其余 <p> 是导航、副标题与页脚。
_EXPLANATION = re.compile(r"<p[^>]*>\s*(?:<[^>]+>\s*)*Explanation:\s*(.*?)</p>", re.S | re.I)
_NAV_WORDS = ("today's apod", "today’s apod", "submissions", "calendar", "discuss", "archive")
_TAG = re.compile(r"<[^>]+>")
# 标题形如「APOD: 2026 October 22 – The First Green Star」
_APOD_TITLE = re.compile(r"APOD:\s*(\d{4})\s+([A-Za-z]+)\s+(\d{1,2})\s*[–—\-]\s*(.+)", re.S)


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


_SITE_TITLES = {"nasa science", "science@nasa", "suggested searches", "page not found"}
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


def warm_sources() -> None:
    """预热 APOD 数据源的 DNS，把冷解析的等待挪出首个请求。

    `science.nasa.gov` 冷缓存首次 getaddrinfo 实测 7.5 秒、第二次 0.00 秒 —— 这笔成本
    只落在新进程的第一次调用上。启动时在后台跑一遍，用户第一次提问就不必等它。
    只做解析与地址校验，不发 HTTP 请求；失败无副作用，真正请求时仍会自己解析。
    串行会让第二个域名排到 7 秒之后，所以两个域名同时解析。
    """
    urls = ("https://science.nasa.gov/feed/?post_type=image-article",
            "https://api.nasa.gov/planetary/apod")

    def resolve(url: str) -> None:
        try:
            public_target(url)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        list(pool.map(resolve, urls))


def _get_json(path: str, params: dict, *, timeout: float | None = None):
    """请求固定 NASA 接口，失败消息不包含密钥和响应正文。"""
    try:
        options = {"timeout": httpx.Timeout(timeout, connect=min(3.0, timeout))} if timeout else {}
        resp = _client().get("https://api.nasa.gov" + path, params=params, **options)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"NASA 接口返回 HTTP {exc.response.status_code}") from None
    except httpx.RequestError:
        raise RuntimeError("NASA 接口连接失败或超时") from None
    try:
        return resp.json()
    except ValueError:
        raise ValueError("NASA 接口未返回有效 JSON") from None


def _apod_data(data, requested: Date | None) -> _ApodData:
    """统一验证 API 和日期页数据，不混合不同来源的字段。"""
    try:
        item = _ApodData.model_validate(data)
    except ValidationError:
        raise ValueError("NASA APOD 返回数据不完整或格式无效") from None
    if requested is not None and item.date != requested:
        raise ValueError("NASA APOD 返回日期与请求日期不一致")
    _validate_apod_content(item)
    return item


def _apod_text(item: _ApodData, source: str, *, mode: str = "NASA APOD（RSS）") -> str:
    """格式化经过校验的单一来源，保留实际日期和获取方式。"""
    label = {"image": "图片", "video": "视频", "other": "媒体"}[item.media_type]
    return (
        f"标题：{item.title}\n"
        f"日期：{item.date.isoformat()}\n"
        f"说明：{item.explanation[:300]}\n"
        f"{label}：{item.url}\n"
        f"来源：{source}\n"
        f"获取方式：{mode}"
    )


def _group(pattern: re.Pattern, text: str) -> str:
    """取第一个捕获组，缺失时给空串。"""
    matched = pattern.search(text)
    return matched.group(1) if matched else ""


def _plain(text: str) -> str:
    """去标签、解实体、压空白，得到可直接放进说明的文本。"""
    return " ".join(html_lib.unescape(_TAG.sub(" ", text)).split())


def _cdata(text: str) -> str:
    """去掉 RSS 字段可能带的 CDATA 包裹，避免 `]]>` 混进正文。"""
    text = text.strip()
    if text.startswith("<![CDATA["):
        text = text[9:]
    if text.endswith("]]>"):
        text = text[:-3]
    return text.strip()


def _looks_like_nav(text: str) -> bool:
    """导航/页脚段落靠关键词辨别——它们也是 <p>，但没有任何天文内容。"""
    lowered = text.lower()
    return sum(word in lowered for word in _NAV_WORDS) >= 2


def _apod_explanation(body: str, description: str) -> str:
    """取正文里以 Explanation: 开头的段落。

    RSS 的 description 只是 WordPress 自动摘要（「The post ... appeared first on ...」），
    不能当说明用；真正的说明在 content:encoded 的正文段落里。
    """
    matched = _EXPLANATION.search(body)
    if matched:
        text = _plain(matched.group(1))
        if len(text) >= 40:
            return text
    candidates = [_plain(p) for p in _PARA.findall(body)]
    usable = [t for t in candidates if len(t) >= 80 and not _looks_like_nav(t)]
    if usable:
        return max(usable, key=len)
    return _plain(description)


def _apod_from_feed(requested: Date | None, timeout: float) -> tuple[dict, str]:
    """从 image-article feed 取 APOD。

    该 feed 的 XML 声明缺空格（`xmlns:apod="..."xmlns:media=...`），标准解析器直接报
    not well-formed，因此按 `<item>` 切块用正则取字段；条目本身是结构完整的。
    """
    feed = fetch_html(_APOD_FEED, timeout=timeout)
    for block in _ITEM.findall(feed):
        link = _group(_ITEM_LINK, block).strip()
        if "/apod-" not in link.lower():
            continue
        matched = _APOD_TITLE.search(_plain(_group(_ITEM_TITLE, block)))
        if not matched:
            continue
        month = _MONTH_INDEX.get(matched.group(2).lower())
        if month is None:
            continue
        day = Date(int(matched.group(1)), month, int(matched.group(3)))
        if requested is not None and day != requested:
            continue
        body = _group(_ITEM_BODY, block)
        frames = _ITEM_FRAME.findall(body)
        images = _ITEM_IMG.findall(body)
        if images:
            media_type, media = "image", html_lib.unescape(images[0])
        elif frames:
            media_type, media = "video", html_lib.unescape(frames[0])
        else:
            media_type, media = "other", link
        return {
            "title": matched.group(4).strip(),
            "date": day.isoformat(),
            "explanation": _apod_explanation(body, _cdata(_group(_ITEM_DESC, block))),
            "media_type": media_type,
            "url": media,
        }, link
    raise ValueError("APOD feed 未包含可核实的条目")


def apod(date: str = "") -> str:
    """获取 APOD（走 NASA Science 的 RSS），空日期表示最新可用。"""
    requested = None
    if date:
        try:
            requested = Date.fromisoformat(date)
            if requested.isoformat() != date or requested < Date(1995, 6, 16):
                raise ValueError
        except ValueError:
            raise ValueError("APOD 日期须为 YYYY-MM-DD，且不早于 1995-06-16") from None
    try:
        data, link = _apod_from_feed(requested, 25.0)
        item = _apod_data(data, requested)
    except (ValueError, RuntimeError, httpx.HTTPError, OSError) as exc:
        reason = redact(exc)[:200] or type(exc).__name__
        logger.warning("[apod] RSS 不可用：%s", reason)
        error = RuntimeError if isinstance(exc, (RuntimeError, httpx.HTTPError, OSError)) else ValueError
        raise error(f"未取得可核实的 APOD；NASA APOD RSS：{reason}") from None
    logger.info("[apod] RSS 成功：date=%s", item.date)
    return _apod_text(item, link, mode="NASA APOD（RSS）")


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
