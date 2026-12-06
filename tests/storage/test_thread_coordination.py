import asyncio
from types import SimpleNamespace

import pytest
from redis.exceptions import ConnectionError

from starforge.core.coordination import ThreadBusy, finish_thread_write, thread_slot
from starforge.core.errors import CheckpointUnavailable


class FakeLeaseRedis:
    def __init__(self):
        self.keys = {}
        self.set_response = None
        self.acquired = asyncio.Event()
        self.offline = False

    async def set(self, key, token, *, nx, px):
        if self.offline:
            raise ConnectionError("test Redis unavailable")
        assert nx and px > 0
        if key in self.keys:
            return None
        self.keys[key] = token
        self.acquired.set()
        if self.set_response is not None:
            await self.set_response.wait()
        return True

    async def eval(self, script, numkeys, key, token, *args):
        if self.offline:
            raise ConnectionError("test Redis unavailable")
        assert numkeys == 1
        if self.keys.get(key) != token:
            return 0
        if "'DEL'" in script:
            del self.keys[key]
        else:
            assert "'PEXPIRE'" in script and args[0] > 0
        return 1


def _worker(redis):
    return SimpleNamespace(state=SimpleNamespace(coordination_redis=redis))


def test_lost_set_response_on_cancellation_does_not_leave_the_thread_busy():
    async def run():
        redis = FakeLeaseRedis()
        redis.set_response = asyncio.Event()
        first, second = _worker(redis), _worker(redis)

        async def acquire():
            async with thread_slot(first, "session", shared=True):
                pytest.fail("cancelled acquisition must not enter the critical section")

        request = asyncio.create_task(acquire())
        async with asyncio.timeout(3):
            await redis.acquired.wait()
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            redis.set_response.set()
            async with thread_slot(second, "session", shared=True):
                pass

    asyncio.run(run())


def test_expired_owner_neither_writes_nor_releases_the_new_owners_lease():
    async def run():
        redis = FakeLeaseRedis()
        first, second = _worker(redis), _worker(redis)
        old_exit = asyncio.Event()
        commits = []

        async def write():
            commits.append("旧轮")

        async def stale_turn():
            async with thread_slot(first, "session", shared=True):
                await old_exit.wait()
                with pytest.raises(CheckpointUnavailable):
                    await finish_thread_write(write)

        stale = asyncio.create_task(stale_turn())
        async with asyncio.timeout(3):
            await redis.acquired.wait()
            redis.keys.clear()  # Simulate a lease lost during the graph run.
            async with thread_slot(second, "session", shared=True):
                old_exit.set()
                await stale
                with pytest.raises(ThreadBusy):
                    async with thread_slot(first, "session", shared=True):
                        pytest.fail("stale cleanup removed the new owner's lease")
        assert commits == []

    asyncio.run(run())


def test_checkpoint_coordination_fails_closed_and_recovers_after_redis_returns():
    async def run():
        redis = FakeLeaseRedis()
        worker = _worker(redis)
        redis.offline = True
        with pytest.raises(CheckpointUnavailable):
            async with thread_slot(worker, "session", shared=True):
                pytest.fail("the unavailable shared lock allowed a write")
        redis.offline = False
        async with thread_slot(worker, "session", shared=True):
            pass

    asyncio.run(run())
