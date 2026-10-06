"""JEV 前置分诊的传输层：一次调用问两个定型问题，**永不抛异常**（失败返回 None）。

调用方是「安全门 × 记忆 × JEV」并行窗口的第三路 —— 它是可选加速，挂了必须
静默回落总指挥原路径（= 现状），绝不能把门和记忆两路带崩。因此本模块的契约：

- **classify 永不抛**：key 未配、超时、HTTP/解析失败 → 一律返回 None 并记日志；
- **criteria 由调用方传入**：判据（`_TEAM_EXPERTS`）在 multiagent 里，反向 import
  会成环 —— 这层只管 HTTP 与解析，业务映射归调用方。

双问题打包在同一次请求里（state 只吃一次、输出免费，成本与单问几乎相同）：

- `route`（choice 7 选 1）：单部分时给哪位专家 —— 返回的是**路由标签**
  （research/teach/…），由调用方转 worker 名；
- `is_compound`（noul）：这句要不要拆 —— >0.5 走原总指挥的 declare_parts。

依据见 `eval/jev_route_check.py` 的三轮评测（route 95.3% / compound v2 91.2% /
复合题在 route 下 conf 高所以两问缺一不可）。
"""

import logging
import os
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

API_URL = "https://api.typesafe.ai/v1/systemone"
# **pin 版本号，不用 jev-latest 别名**：alias 会随新版本移动 —— 阈值是对着
# 某个版本的 confidence 分布调的，别名一漂阈值就静默失效、评测也没法复现
# （官方 models 页自己建议 pin：调过阈值的按版本 ID 钉住，升级时自己重测）。
# 评测三轮时 alias 恰指向 1.13.0（响应 model 字段记录），pin 住行为一致。
DEFAULT_MODEL = "jev-1.13.0"
# p50 366ms / p95 1304ms（评测实测）。1.5s 上限：超时的代价只是白白回落
# （丢直答收益、不产生错误），拖窗口的代价是主链路变慢 —— 宁可误超时。
# 1.3s 的 p95 留 0.2s 抖动余量；即便极端情况下拖到 1.5s，实测安全门
# （p50 3.53s，最短 2.06s）也仍在它之后完成，窗口不吃亏。
DEFAULT_TIMEOUT = 1.5

# 快路径三态（评审建议的灰度开关）：
#   off    —— 窗口不发请求（等同没接 JEV，回落现状）
#   shadow —— 照常分诊并判定，但**只记日志不顶替**（收集题库外真实问法的分布）
#   on     —— 正常顶替（默认：本地单用户已全量验证，静默失效比风险更糟）
#   非法值 —— 按 shadow：显式写了但拼错说明有意图，解析失败只许保守、不许增强
MODE_ENV = "JEV_FASTPATH_MODE"

_invalid_mode_warned = False


def fastpath_mode() -> str:
    """读三态开关；非法值按 shadow 处理（值只在这里解释一次）。

    顶替会跳过 supervisor 红线复核 —— fail 开关解析失败时落到「最强能力」是
    反向的：写了 `=of` 想关的人不该被静默顶替。告警只打一次（每轮会读多次）。
    """
    global _invalid_mode_warned
    mode = (os.environ.get(MODE_ENV) or "on").strip().lower()
    if mode in ("off", "shadow", "on"):
        return mode
    if not _invalid_mode_warned:
        _invalid_mode_warned = True
        logger.warning("[%s] 非法值 %r → 按 shadow 处理（不顶替）", MODE_ENV, mode)
    return "shadow"

# 与 _SUPERVISOR_PROMPT 同语义（专家管什么、边界怎么分在 criteria 里），
# 不额外加料 —— 加了就是在测提示词工程，不是测现网判据迁移。
_ROUTE_INSTRUCTIONS = "把这句用户请求交给最合适的一位专家。判据与易混边界见各选项描述。"
# 对齐 _SUPERVISOR_PROMPT 的拆分契约（评测 v2 指令：v1 只抄「同类只算一个」半句，
# zero-shot 下模型把「先查X再讲Y」都当成同类，14 道复合漏判 9）。
_COMPOUND_INSTRUCTIONS = (
    "这句用户请求需要拆成多个部分、分别交给不同专家吗？判据："
    "两件事如果属于**不同类处理方式**——查资料写报告、讲故事做科普、算今晚哪看、"
    "取 NASA 数据、日常闲聊、安全拒绝——就是多个部分；"
    "只有两件事都是同一种处理方式（比如两句都是查资料）才算一个部分，不要凑数硬拆。"
)


@dataclass(frozen=True)
class JevHint:
    """一次分诊的结果。`choice` 是路由标签（不是 worker 名），转换归调用方。

    `compound_p` 是 noul 的**原始概率**（is_compound 是它的 >0.5 二值化）。
    直答判定要看原始值：复合题漏判代价不对称（评审第 2 条），单意图直答必须
    要求**强**单意图证据（p ≤ 0.2），0.2~0.5 是灰区 —— 灰区回落。
    """

    choice: str
    confidence: float
    is_compound: bool
    compound_p: float
    model: str


async def classify(
    request: str,
    criteria: dict[str, str],
    *,
    model: str = DEFAULT_MODEL,
    timeout: float = DEFAULT_TIMEOUT,
) -> JevHint | None:
    """问一次 JEV（route + is_compound）。**永不抛**：任何失败 → None（回落）。"""
    if fastpath_mode() == "off":
        return None  # 显式关闭：连请求都不发（等同没接 JEV）
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not key or not request or not criteria:
        return None  # 未配置/空入参是常态（没接 JEV 的部署），静默回落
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
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            resp = await client.post(
                API_URL,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
            )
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
            )
    except Exception as exc:  # noqa: BLE001 —— 契约就是全吞：可选加速不许带崩主链
        logger.warning("[jev] 分诊失败（回落总指挥）%s: %s",
                       type(exc).__name__, exc)
        return None
    logger.debug("[jev] %s conf=%.2f compound=%s · %.0fms",
                 hint.choice, hint.confidence, hint.is_compound,
                 (time.monotonic() - t0) * 1000)
    if not hint.choice:
        return None
    return hint
