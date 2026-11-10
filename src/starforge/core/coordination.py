"""跨 worker 的搜索合并和问答容量；Redis 故障时保留进程内保护。"""

import asyncio
import hashlib
import logging
import math
import threading
import uuid
from contextlib import asynccontextmanager, contextmanager

from redis.asyncio import Redis as AsyncRedis

from starforge.config import settings
from starforge.core.cache_metrics import observe
from starforge.core.redis_runtime import coordination_error, connection_args, get_coordination_redis

logger = logging.getLogger(__name__)

_ACQUIRE_SLOT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[2]), ARGV[3])
redis.call('PEXPIRE', KEYS[1], ARGV[2])
return 1
"""


@contextmanager
def search_singleflight(query: str):
    """用唯一令牌的 Redis 租约合并昂贵搜索；长调用自动续租。"""
    from starforge.core.cache import semantic_cache_enabled
    if not settings.redis_coordination_enabled or not semantic_cache_enabled():
        yield True
        return
    with observe("coordination", "search") as event:
        r = get_coordination_redis()
        if r is None:
            event["outcome"] = "unavailable"
            yield True
            return
        token = hashlib.sha256((settings.user_id + "\0" + query).encode()).hexdigest()
        lock = r.lock(f"{settings.redis_cache_namespace}:lease:search:{token}",
                      timeout=settings.search_lease_seconds,
                      blocking_timeout=settings.search_wait_seconds,
                      thread_local=False)
        try:
            acquired = lock.acquire()
        except Exception as exc:
            coordination_error(exc)
            event["outcome"] = "unavailable"
            yield True
            return
        if not acquired:
            event["outcome"] = "timeout"
            yield False
            return
        stop = threading.Event()

        def renew():
            while not stop.wait(settings.search_lease_seconds / 3):
                try:
                    lock.extend(settings.search_lease_seconds, replace_ttl=True)
                except Exception as exc:
                    coordination_error(exc)
                    logger.warning("搜索去重租约续期失败（%s）", type(exc).__name__)
                    return

        worker = threading.Thread(target=renew, daemon=True)
        worker.start()
        event["outcome"] = "leader"
        try:
            yield True
        finally:
            stop.set()
            worker.join(timeout=settings.redis_cache_timeout + 0.1)
            try:
                lock.release()
            except Exception as exc:
                coordination_error(exc)


@asynccontextmanager
async def ask_slot(app):
    """服务端时钟与 ZSET 租期实现共享上限；请求总超时必须包住此上下文。"""
    if not settings.redis_coordination_enabled:
        yield
        return
    client = getattr(app.state, "coordination_redis", None)
    if client is None:
        client = app.state.coordination_redis = AsyncRedis.from_url(
            settings.checkpoint_redis_url, **connection_args(),
        )
    key = settings.redis_cache_namespace + ":lease:asks"
    token = uuid.uuid4().hex
    # 比整轮总预算多 30 秒，活跃请求不会因排队/执行时间而提前丢失容量。
    lease_ms = math.ceil((settings.answer_deadline_seconds + 30) * 1000)
    acquired = False
    lease_possible = False
    try:
        while True:
            try:
                lease_possible = True
                acquired = bool(await client.eval(
                    _ACQUIRE_SLOT, 1, key, settings.max_concurrent_asks, lease_ms, token,
                ))
                lease_possible = acquired
            except Exception as exc:
                coordination_error(exc)
                logger.warning("共享问答容量不可用，使用进程内上限（%s）", type(exc).__name__)
                break
            if acquired:
                break
            await asyncio.sleep(0.1)
        yield
    finally:
        # 超时/取消可能发生在服务端提交后、客户端收到回复前，仍要清自己的 token。
        if lease_possible:
            try:
                async with asyncio.timeout(settings.redis_cache_timeout):
                    await client.zrem(key, token)
            except Exception as exc:
                coordination_error(exc)


async def close_coordination(app) -> None:
    client = getattr(app.state, "coordination_redis", None)
    app.state.coordination_redis = None
    if client is not None:
        await client.aclose()
