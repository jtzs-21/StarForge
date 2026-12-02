"""问答的执行限制与请求级评测策略。"""

from contextlib import contextmanager
from contextvars import ContextVar

MAX_SUBTASKS = 10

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
