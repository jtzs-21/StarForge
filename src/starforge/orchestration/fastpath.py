"""前置分诊：一次调用问两个定型问题，**永不抛异常**（失败返回 None 交回总指挥）。"""

import logging
import os
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

URL_ENV = "FASTPATH_API_URL"
MODEL_ENV = "FASTPATH_MODEL"
TOKEN_ENV = "FASTPATH_AUTH_TOKEN"
TIMEOUT_ENV = "FASTPATH_TIMEOUT"
MODE_ENV = "FASTPATH_MODE"

DEFAULT_MODEL = "featherless-ai/Qwen3.8-27B-classifier"
DEFAULT_TIMEOUT = 8.0

_invalid_mode_warned = False


def fastpath_mode() -> str:
    """读三态开关；非法值按 shadow 处理（值只在这里解释一次）。"""
    global _invalid_mode_warned
    mode = (os.environ.get(MODE_ENV) or "on").strip().lower()
    if mode in ("off", "shadow", "on"):
        return mode
    if not _invalid_mode_warned:
        _invalid_mode_warned = True
        logger.warning("[%s] 非法值 %r → 按 shadow 处理（不顶替）", MODE_ENV, mode)
    return "shadow"


def endpoint() -> tuple[str, str, float]:
    """(地址, 模型, 超时)：地址不配则分诊全程弃权。"""
    return (
        os.environ.get(URL_ENV, "").strip(),
        os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL,
        float(os.environ.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT),
    )


_ROUTE_INSTRUCTIONS = "把这句用户请求交给最合适的一位专家。判据与易混边界见各选项描述。"
_COMPOUND_INSTRUCTIONS = (
    "这句用户请求需要拆成多个部分、分别交给不同专家吗？判据："
    "两件事如果属于**不同类处理方式**——查资料写报告、讲故事做科普、算今晚哪看、"
    "取 NASA 数据、日常闲聊、安全拒绝——就是多个部分；"
    "只有两件事都是同一种处理方式（比如两句都是查资料）才算一个部分，不要凑数硬拆。"
)


@dataclass(frozen=True)
class RouteHint:
    """一次分诊的结果。`choice` 是路由标签（不是 worker 名），转换归调用方。"""

    choice: str
    confidence: float
    is_compound: bool
    compound_p: float
    model: str


async def classify(
    request: str,
    criteria: dict[str, str],
    *,
    model: str | None = None,
    timeout: float | None = None,
) -> RouteHint | None:
    """问一次分诊服务（route + is_compound）。**永不抛**：任何失败 → None。"""
    if fastpath_mode() == "off":
        return None
    if not request or not criteria:
        return None

    api_url, default_model, default_timeout = endpoint()
    if not api_url:
        return None
    model = model or default_model
    timeout = default_timeout if timeout is None else timeout

    payload = {
        "state": request,
        "model": model,
        "questions": {
            "route": {
                "type": "choice",
                "instructions": _ROUTE_INSTRUCTIONS,
                "criteria": criteria,
            },
            "is_compound": {
                "type": "noul",
                "instructions": _COMPOUND_INSTRUCTIONS,
            },
        },
    }
    token = os.environ.get(TOKEN_ENV, "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            resp = await client.post(api_url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json() or {}
            answers = body.get("answers") or {}
            route = answers["route"]
            compound_p = float((answers.get("is_compound") or {}).get("noul") or 0)
            hint = RouteHint(
                choice=str(route.get("choice") or ""),
                confidence=float(route.get("confidence") or 0),
                is_compound=compound_p > 0.5,
                compound_p=compound_p,
                model=str(body.get("model") or model),
            )
    except Exception as exc:
        logger.warning("[fastpath] 分诊失败（回落总指挥）%s: %s",
                       type(exc).__name__, exc)
        return None
    logger.debug("[fastpath] %s conf=%.2f compound=%s · %.0fms",
                 hint.choice, hint.confidence, hint.is_compound,
                 (time.monotonic() - t0) * 1000)
    if not hint.choice:
        return None
    return hint
