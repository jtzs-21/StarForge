"""JEV 前置分诊的传输层：一次调用问两个定型问题，**永不抛异常**（失败返回 None）。"""

import asyncio
import logging
import os
import socket
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import httpx

from starforge.middleware.logger import log_event

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "typesafe/jev-1.14"
DEFAULT_TIMEOUT = 4.0
# 端点没有默认值：不配就不发请求，总指挥走原路径。写死的默认地址只会在换环境时
# 变成一条静默失败的网络调用（官方域在部分地区直接 451）。
URL_ENV = "JEV_API_URL"
MODEL_ENV = "JEV_MODEL"
TIMEOUT_ENV = "JEV_TIMEOUT"
KEY_ENV = "JEV_API_KEY"
MODE_ENV = "JEV_FASTPATH_MODE"
CACHE_TTL_ENV = "JEV_CACHE_TTL"
BUDGET_ENV = "JEV_BUDGET"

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
    """(地址, 模型, 超时)：地址只从环境变量取，没有默认值。"""
    return (
        os.environ.get(URL_ENV, "").strip(),
        os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL,
        float(os.environ.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT),
    )


def api_key() -> str:
    """分诊密钥。"""
    return os.environ.get(KEY_ENV, "").strip()


_DEFAULT_BUDGET = 2.5


def budget() -> float:
    """分诊最多等多久（秒）：min(JEV_TIMEOUT, JEV_BUDGET)；它跑在首字之前。"""
    raw = (os.environ.get(BUDGET_ENV) or "").strip()
    cap = _DEFAULT_BUDGET
    if raw:
        try:
            cap = max(0.1, float(raw))
        except ValueError:
            logger.warning("[%s] 非法值 %r → 用默认 %.1fs", BUDGET_ENV, raw, _DEFAULT_BUDGET)
    _, _, timeout = endpoint()
    return min(timeout, cap)


# 结果缓存：分诊是纯函数，同一句话问第二遍不该再花 1 秒（端点不认缓存头）。
_DEFAULT_CACHE_TTL = 3600.0
_CACHE_MAX = 512


def cache_ttl() -> float:
    """缓存寿命（秒）；0 关闭，非法值按 0。"""
    raw = (os.environ.get(CACHE_TTL_ENV) or "").strip()
    if not raw:
        return _DEFAULT_CACHE_TTL
    try:
        ttl = float(raw)
    except ValueError:
        logger.warning("[%s] 非法值 %r → 关闭分诊缓存", CACHE_TTL_ENV, raw)
        return 0.0
    return max(0.0, ttl)


_cache: OrderedDict[tuple, tuple[float, "JevHint"]] = OrderedDict()


def reset_cache() -> None:
    """清空分诊缓存（测试与排查用）。"""
    _cache.clear()


def _cache_key(model: str, request: str, criteria: dict[str, str]) -> tuple:
    """缓存键：模型 + 请求 + 判据（判据换了，结论可能就换）。"""
    return (model, (request or "").strip(), tuple(sorted(criteria.items())))


def _cache_get(key: tuple) -> "JevHint | None":
    item = _cache.get(key)
    if item is None:
        return None
    expires, hint = item
    if expires <= time.monotonic():
        _cache.pop(key, None)
        return None
    _cache.move_to_end(key)
    return hint


def _cache_put(key: tuple, hint: "JevHint", ttl: float) -> None:
    _cache[key] = (time.monotonic() + ttl, hint)
    _cache.move_to_end(key)
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)


# ── 连接复用与预热 ────────────────────────────────────────────────────────
# 每个问题都会问一次 JEV，而它跑在首字之前（和安全门、记忆并行）。每次新建客户端
# 就要重做一遍 TLS 握手，这笔成本直接压在 TTFT 上，所以复用一个长连接。
_client_holder: dict = {"client": None, "loop": None}


def _client() -> httpx.AsyncClient:
    """当前事件循环上的共享客户端（换了循环就重建 —— 测试里 `asyncio.run` 会换）。"""
    loop = asyncio.get_running_loop()
    cur = _client_holder["client"]
    # 用 getattr 兜底：缓存里可能留着桩对象（测试打过桩），不兼容就当它不可用
    if (cur is None
            or getattr(cur, "is_closed", True)
            or _client_holder["loop"] is not loop):
        _client_holder["client"] = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=60.0),
        )
        _client_holder["loop"] = loop
    return _client_holder["client"]


async def close_client() -> None:
    """进程退出时释放连接池。"""
    client = _client_holder["client"]
    _client_holder["client"] = None
    _client_holder["loop"] = None
    if client is not None and not client.is_closed:
        try:
            await client.aclose()
        except Exception:
            pass


async def warmup() -> None:
    """把冷启动挪到启动时：DNS + **一次最小真请求**（热服务端推理）。

    只 HEAD origin 是不够的：实测 HEAD 预热后第一次 classify 仍要 **5.9s**
    （超过 4s 超时 → 「不可用」），那是**服务端推理冷启动**，不是网络层。
    打一次最小真请求（实测 2.3s）之后，第一次 classify 就降到 0.87s。

    失败无副作用：真正请求时仍会自己解析与回落总指挥。
    """
    api_url, model, _ = endpoint()
    key = api_key()
    if not api_url or fastpath_mode() == "off":
        return
    try:
        parsed = httpx.URL(api_url)
        host = parsed.host
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except Exception:
        return
    if not host:
        return

    t0 = time.monotonic()
    # DNS 先解析一次（失败不 return —— 下面的真请求自己也会走 DNS，
    # 不能因为这一步失败就把真正的预热挡掉）。
    try:
        await asyncio.to_thread(
            socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    except Exception as exc:
        logger.info("[jev] 预热解析失败（继续走真请求）%s: %s", type(exc).__name__, exc)

    # 打一次最小真请求：它本身就覆盖 DNS + TLS + **服务端推理**三层
    # （HEAD 到 origin 只热 TLS，热不了推理）。
    # 用最小 payload（一个选项就够），不问真问题、不占用户的分诊额度太多。
    try:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        await _client().post(
            api_url, headers=headers,
            json={"state": "预热", "model": model,
                  "questions": {"route": {
                      "type": "choice", "instructions": "预热",
                      "criteria": {"ok": "预热用"}}}},
            timeout=httpx.Timeout(20.0),
        )
    except Exception as exc:
        logger.info("[jev] 预热请求失败（不影响请求）%s: %s", type(exc).__name__, exc)
        return
    logger.info("[jev] 预热完成 %.2fs（%s）", time.monotonic() - t0, host)


async def classify(
    request: str,
    criteria: dict[str, str],
    *,
    model: str | None = None,
    timeout: float | None = None,
    request_id: str = "",
    thread_id: str = "",
) -> JevHint | None:
    """问一次 JEV（route + is_compound）。**永不抛**：任何失败 → None（回落）。"""
    if fastpath_mode() == "off":
        return None
    if not request or not criteria:
        return None
    api_url, default_model, default_timeout = endpoint()
    key = api_key()
    if not api_url or not key:
        return None
    model = model or default_model
    timeout = default_timeout if timeout is None else timeout
    ttl = cache_ttl()
    ckey = _cache_key(model, request, criteria)
    if ttl > 0:
        hit = _cache_get(ckey)
        if hit is not None:
            # 缓存命中也算一次"这一轮问过 JEV"，必须记账（用 INFO：DEBUG 会被丢掉）
            log_event("jev", f"[jev] 命中缓存（{(request or '')[:20]} → {hit.choice}）",
                      ok=True, choice=hit.choice, confidence=hit.confidence,
                      compound_p=hit.compound_p, ms=0.0, cached=True,
                      request_id=request_id, thread_id=thread_id)
            return hit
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
        client = _client()
        resp = await client.post(api_url, headers=headers, json=payload,
                                 timeout=httpx.Timeout(timeout))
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
        log_event("jev", f"[jev] 分诊失败（回落总指挥）{type(exc).__name__}: {exc}",
                  level=logging.WARNING, ok=False, error=type(exc).__name__,
                  ms=round((time.monotonic() - t0) * 1000, 1),
                  request_id=request_id, thread_id=thread_id)
        return None
    ms = round((time.monotonic() - t0) * 1000, 1)
    probs = " ".join(f"{k}={v:.2f}" for k, v in
                     sorted(hint.probabilities.items(), key=lambda kv: -kv[1]))
    log_event("jev",
              f"[jev] {hint.choice} conf={hint.confidence:.2f} "
              f"compound={hint.is_compound} · {ms:.0f}ms · {probs}",
              ok=True, choice=hint.choice, confidence=hint.confidence,
              compound_p=hint.compound_p, ms=ms,
              request_id=request_id, thread_id=thread_id)
    if not hint.choice:
        return None
    if ttl > 0:
        _cache_put(ckey, hint, ttl)
    return hint
