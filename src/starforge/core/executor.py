"""限制同步外部调用的线程与排队数量。"""

from concurrent.futures import Executor, ThreadPoolExecutor
import threading


class BusyExecutor(RuntimeError):
    """同步服务容量已满，调用方应降级而非继续排队。"""


class BoundedExecutor(Executor):
    """运行中的任务保留容量，协程超时不能使底层线程重复超卖。"""

    def __init__(self, max_workers: int, pending: int = 0, *, name: str):
        self._slots = threading.BoundedSemaphore(max_workers + pending)
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=name)

    def submit(self, fn, /, *args, **kwargs):
        if not self._slots.acquire(blocking=False):
            raise BusyExecutor("外部服务容量已满")
        try:
            future = self._pool.submit(fn, *args, **kwargs)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)
