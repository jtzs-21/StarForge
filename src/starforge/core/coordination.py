"""跨 worker 的搜索合并和问答容量；Redis 故障时保留进程内保护。"""

import asyncio
import hashlib
import logging
import math
import threading
import uuid
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from anyio import CancelScope
from langgraph.checkpoint.redis.util import to_storage_safe_id
from redis.asyncio import Redis as AsyncRedis

from starforge.config import settings
from starforge.core.cache_metrics import observe
from starforge.core.errors import CheckpointUnavailable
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


_RELEASE_THREAD = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""
_RENEW_THREAD = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('PEXPIRE', KEYS[1], ARGV[2]) end
return 0
"""
_THREAD_LEASE_GRACE = 30
_thread_renew = ContextVar("thread_renew", default=None)
_thread_lease = ContextVar("thread_lease", default=None)
_answer_timeout = ContextVar("answer_timeout", default=None)
_operation_app = ContextVar("thread_operation_app", default=None)
_thread_writes: set[asyncio.Task] = set()


class ThreadBusy(RuntimeError):
    """同一会话已有一个修改操作。"""


@dataclass(frozen=True)
class ThreadLease:
    thread_id: str
    key: str
    token: str


def thread_lease_key(thread_id: str) -> str:
    storage_id = to_storage_safe_id(thread_id)
    return "starforge:checkpoint:lease:thread:" + hashlib.sha256(storage_id.encode()).hexdigest()


def current_thread_lease() -> ThreadLease | None:
    return _thread_lease.get()


def _async_coordination_client(app):
    client = getattr(app.state, "coordination_redis", None)
    if client is None:
        client = app.state.coordination_redis = AsyncRedis.from_url(
            settings.checkpoint_redis_url, **connection_args(),
        )
    return client


async def _settle_task(task):
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with CancelScope(shield=True):
            # Repeated cancellation must not interrupt bounded Redis cleanup.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        if not task.cancelled():
            task.exception()
        raise


@asynccontextmanager
async def thread_slot(app, thread_id: str, *, shared: bool, answer_timeout=None):
    """互斥一条会话的回答、删除和压缩。Redis 不可用时拒绝写入。"""
    if getattr(app.state, "checkpoint_closing", False):
        raise CheckpointUnavailable("会话服务正在关闭，请稍后重试")
    if not shared:
        active = getattr(app.state, "active_threads", None)
        if active is None:
            active = app.state.active_threads = set()
        if thread_id in active:
            raise ThreadBusy
        active.add(thread_id)
        deadline = _answer_timeout.set(answer_timeout)
        owner = _operation_app.set(app)
        try:
            yield
        finally:
            _answer_timeout.reset(deadline)
            _operation_app.reset(owner)
            active.remove(thread_id)
        return

    # 使用 checkpoint 实例和固定前缀，缓存命名空间与开关不影响会话互斥。
    key = thread_lease_key(thread_id)
    token = uuid.uuid4().hex
    lease_ms = math.ceil((settings.answer_deadline_seconds + _THREAD_LEASE_GRACE) * 1000)
    client = _async_coordination_client(app)
    lease_possible = True

    async def renew():
        if not await client.eval(_RENEW_THREAD, 1, key, token, lease_ms):
            raise CheckpointUnavailable("会话修改租约已失效，请稍后重试")

    try:
        try:
            lease_possible = bool(await client.set(key, token, nx=True, px=lease_ms))
        except Exception as exc:
            raise CheckpointUnavailable("无法取得会话修改租约，请稍后重试") from exc
        if not lease_possible:
            raise ThreadBusy
        scope = _thread_renew.set(renew)
        lease_scope = _thread_lease.set(ThreadLease(thread_id, key, token))
        deadline = _answer_timeout.set(answer_timeout)
        owner = _operation_app.set(app)
        try:
            yield
        finally:
            _answer_timeout.reset(deadline)
            _operation_app.reset(owner)
            _thread_lease.reset(lease_scope)
            _thread_renew.reset(scope)
    finally:
        # 即使客户端在收到 SET 响应前被取消，也只清自己的租约。
        if lease_possible:
            async def release():
                try:
                    async with asyncio.timeout(settings.redis_cache_timeout):
                        await client.eval(_RELEASE_THREAD, 1, key, token)
                except Exception:
                    logger.warning("释放会话租约失败，等待自动过期", exc_info=True)

            await _settle_task(asyncio.create_task(release()))


async def finish_thread_write(write, *, atomic=False):
    """有界等待写入回执，连接断开时先收尾再释放租约。"""
    budget = _answer_timeout.get()
    app = _operation_app.get()
    if app is not None and getattr(app.state, "checkpoint_closing", False):
        raise CheckpointUnavailable("会话服务正在关闭，请稍后重试")
    if budget is not None and (deadline := budget.when()) is not None:
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError
        # A dispatched commit has its own bounded acknowledgement window.
        budget.reschedule(None)

    async def run():
        async with asyncio.timeout(_THREAD_LEASE_GRACE - 5):
            renew = _thread_renew.get()
            # Redis checkpoint scripts check the lease at the mutation itself.
            if renew is not None and not atomic:
                await renew()
            return await write()

    task = asyncio.create_task(run())
    _thread_writes.add(task)
    task.add_done_callback(_thread_writes.discard)
    return await _settle_task(task)


async def drain_thread_writes():
    loop = asyncio.get_running_loop()
    writes = [task for task in _thread_writes if task.get_loop() is loop]
    if writes:
        await asyncio.gather(*(asyncio.shield(task) for task in writes), return_exceptions=True)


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
    client = _async_coordination_client(app)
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
            async def release():
                try:
                    async with asyncio.timeout(settings.redis_cache_timeout):
                        await client.zrem(key, token)
                except Exception as exc:
                    coordination_error(exc)

            await _settle_task(asyncio.create_task(release()))


async def close_coordination(app) -> None:
    client = getattr(app.state, "coordination_redis", None)
    app.state.coordination_redis = None
    if client is not None:
        await client.aclose()
