"""JEV 前置分诊的传输层：一次调用问两个定型问题，**永不抛异常**（失败返回 None）。"""

import logging
import os
import time
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)

API_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-1.14"
# 密钥优先读 JEV_API_KEY；TYPESAFE_API_KEY 是历史名，保留回落。走代理端点时两者都可能装
# 的是别家的 key（如 OpenRouter），所以名字不再假定来源。
KEY_ENVS = ("JEV_API_KEY", "TYPESAFE_API_KEY")
MODE_ENV = "JEV_FASTPATH_MODE"
DEFAULT_TIMEOUT = 1.5

URL_ENV = "JEV_API_URL"
MODEL_ENV = "JEV_MODEL"
TIMEOUT_ENV = "JEV_TIMEOUT"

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

_ROUTE_INSTRUCTIONS = "把这句用户请求交给最合适的一位专家。判据与易混边界见各选项描述。"
_COMPOUND_INSTRUCTIONS = (
    "这句用户请求需要拆成多个部分、分别交给不同专家吗？判据："
    "两件事如果属于**不同类处理方式**——查资料写报告、讲故事做科普、算今晚哪看、"
    "取 NASA 数据、日常闲聊、安全拒绝——就是多个部分；"
    "只有两件事都是同一种处理方式（比如两句都是查资料）才算一个部分，不要凑数硬拆。"
)


@dataclass(frozen=True)
class JevHint:
    """一次分诊的结果。`choice` 是路由标签（不是 worker 名），转换归调用方。"""

    choice: str
    confidence: float
    is_compound: bool
    compound_p: float
    model: str
    # jev-1.14 起返回全标签分布，用来解释「为什么置信度只有 0.7」；老版本没有这个字段。
    probabilities: dict[str, float] = field(default_factory=dict)


def endpoint() -> tuple[str, str, float]:
    """(地址, 模型, 超时)：默认连 typesafe，可用环境变量换成兼容端点。"""
    return (
        os.environ.get(URL_ENV, "").strip() or API_URL,
        os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL,
        float(os.environ.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT),
    )


def api_key() -> str:
    """分诊密钥：JEV_API_KEY 优先，回落历史名 TYPESAFE_API_KEY。"""
    for name in KEY_ENVS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


async def classify(
    request: str,
    criteria: dict[str, str],
    *,
    model: str | None = None,
    timeout: float | None = None,
) -> JevHint | None:
    """问一次 JEV（route + is_compound）。**永不抛**：任何失败 → None（回落）。"""
    if fastpath_mode() == "off":
        return None
    if not request or not criteria:
        return None
    api_url, default_model, default_timeout = endpoint()
    model = model or default_model
    timeout = default_timeout if timeout is None else timeout
    key = api_key()
    if not key and "typesafe" in api_url:
        return None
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
    t0 = time.monotonic()
    try:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            resp = await client.post(api_url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json() or {}
            answers = body.get("answers") or {}
            route = answers["route"]
            compound_p = float((answers.get("is_compound") or {}).get("noul") or 0)
            hint = JevHint(
                choice=str(route.get("choice") or ""),
                confidence=float(route.get("confidence") or 0),
                is_compound=compound_p > 0.5,
                compound_p=compound_p,
                model=str(body.get("model") or model),
                probabilities={str(k): float(v)
                               for k, v in (route.get("probabilities") or {}).items()},
            )
    except Exception as exc:
        logger.warning("[jev] 分诊失败（回落总指挥）%s: %s",
                       type(exc).__name__, exc)
        return None
    logger.debug("[jev] %s conf=%.2f compound=%s · %.0fms · %s",
                 hint.choice, hint.confidence, hint.is_compound,
                 (time.monotonic() - t0) * 1000,
                 " ".join(f"{k}={v:.2f}" for k, v in
                          sorted(hint.probabilities.items(), key=lambda kv: -kv[1])))
    if not hint.choice:
        return None
    return hint
