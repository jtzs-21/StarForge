"""Redis 缓存模块 —— 外部调用点的可选加速层。

设计原则：
- **可选依赖**：Redis 不可用（未启动/连接失败）时，所有缓存函数静默降级
  （返回 miss），业务照常执行，不抛异常。
- **短 TTL**：缓存用短过期时间（如记忆检索 60s），写频繁场景下不因每次
  写入而全失效，只短暂保留"短时间内重复查询"的价值。
"""

import json
import logging

import redis

from starforge.config import settings

logger = logging.getLogger(__name__)

_r = None  # None=未初始化，False=不可用，Redis=可用


def _get_redis():
    global _r
    if _r is None:
        try:
            client = redis.Redis.from_url(
                settings.redis_url, socket_timeout=1, decode_responses=True
            )
            client.ping()
            _r = client
        except Exception as exc:
            logger.warning("Redis 不可用，缓存降级：%s", exc)
            _r = False
    return _r if _r else None


def cache_get(key: str):
    """读缓存（JSON 反序列化）。miss 或 Redis 不可用时返回 None。"""
    r = _get_redis()
    if r is None:
        return None
    try:
        raw = r.get(key)
        return json.loads(raw) if raw is not None else None
    except Exception:
        return None


def cache_set(key: str, value, ttl: int) -> None:
    """写缓存（JSON 序列化）。Redis 不可用或失败时静默忽略。"""
    r = _get_redis()
    if r is None:
        return
    try:
        r.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)
    except Exception:
        pass
