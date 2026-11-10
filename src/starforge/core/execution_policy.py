"""请求级执行策略：测评不改变同进程其他请求的缓存/沉淀开关。"""

from contextlib import contextmanager
from contextvars import ContextVar

_evaluating = ContextVar("starforge_evaluating", default=False)


def is_evaluating() -> bool:
    return _evaluating.get()


@contextmanager
def evaluation_scope():
    token = _evaluating.set(True)
    try:
        yield
    finally:
        _evaluating.reset(token)
