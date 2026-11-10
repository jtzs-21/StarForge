"""可选缓存连接的短超时、冷却恢复和生命周期。"""

import logging
import threading
import time
from urllib.parse import urlsplit

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from starforge.config import settings

logger = logging.getLogger(__name__)
_r = None
_retry_at = 0.0
_lock = threading.Lock()
_coord_r = None
_coord_retry_at = 0.0
_coord_lock = threading.Lock()


def connection_args(*, checkpoint: bool = False) -> dict:
    return {
        "socket_connect_timeout": settings.redis_connect_timeout,
        "socket_timeout": settings.redis_checkpoint_timeout if checkpoint else settings.redis_cache_timeout,
        "retry": Retry(NoBackoff(), 0),
        "health_check_interval": 30,
        "max_connections": settings.redis_max_connections,
    }


def get_cache_redis():
    global _r, _retry_at
    if time.monotonic() < _retry_at:
        return None
    if _r is not None:
        return _r
    with _lock:
        if time.monotonic() < _retry_at:
            return None
        if _r is not None:
            return _r
        client = None
        try:
            client = redis.Redis.from_url(
                settings.cache_redis_url, decode_responses=True, **connection_args(),
            )
            client.ping()
            _r = client
        except Exception as exc:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    logger.debug("失败连接清理异常", exc_info=True)
            _retry_at = time.monotonic() + settings.redis_retry_cooldown
            logger.warning("Redis 缓存连接失败，冷却后重试（%s）", type(exc).__name__)
    return _r


def get_coordination_redis():
    """协调租约优先使用 checkpoint 实例，避免独立缓存的淘汰策略移除租约。"""
    global _coord_r, _coord_retry_at
    if settings.cache_redis_url == settings.checkpoint_redis_url:
        return get_cache_redis()
    if time.monotonic() < _coord_retry_at:
        return None
    if _coord_r is not None:
        return _coord_r
    with _coord_lock:
        if time.monotonic() < _coord_retry_at:
            return None
        if _coord_r is None:
            client = None
            try:
                client = redis.Redis.from_url(settings.checkpoint_redis_url,
                                              decode_responses=True, **connection_args())
                client.ping()
                _coord_r = client
            except Exception as exc:
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        logger.debug("失败协调连接清理异常", exc_info=True)
                _coord_retry_at = time.monotonic() + settings.redis_retry_cooldown
                logger.warning("Redis 协调连接暂不可用（%s）", type(exc).__name__)
    return _coord_r


def coordination_error(exc: Exception) -> None:
    global _coord_retry_at
    if settings.cache_redis_url == settings.checkpoint_redis_url:
        cache_error(exc)
    else:
        _coord_retry_at = time.monotonic() + settings.redis_retry_cooldown
        logger.debug("Redis 协调操作失败（%s）", type(exc).__name__)


def cache_error(exc: Exception) -> None:
    """连接错误暂时熔断；协议/数据错误不会阻止其他键的读取。"""
    global _retry_at
    cause = exc
    while cause is not None:
        if isinstance(cause, (redis.ConnectionError, redis.TimeoutError)):
            _retry_at = time.monotonic() + settings.redis_retry_cooldown
            break
        cause = cause.__cause__
    logger.debug("Redis 可选操作失败（%s）", type(exc).__name__)


def close_cache() -> None:
    global _r, _retry_at, _coord_r, _coord_retry_at
    with _lock:
        client, _r = _r, None
        _retry_at = 0.0
    if client is not None:
        client.close()
    with _coord_lock:
        client, _coord_r = _coord_r, None
        _coord_retry_at = 0.0
    if client is not None:
        client.close()


def shared_instance() -> bool:
    # DB 编号和用户名不能隔离同一服务的内存与淘汰策略。
    def endpoint(url):
        parsed = urlsplit(url)
        return parsed.scheme, parsed.hostname, parsed.port or 6379
    return endpoint(settings.cache_redis_url) == endpoint(settings.checkpoint_redis_url)
