from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeoutError


class CheckpointUnavailable(RuntimeError):
    """持久会话暂不可用；禁止静默创建另一份内存会话。"""


class CheckpointOutcomeUnknown(CheckpointUnavailable):
    """The commit may have executed, but its result could not be confirmed."""

    def __init__(self, request_id: str):
        super().__init__("无法确认本次会话操作是否完成，请核对会话后再重试")
        self.request_id = request_id


def is_storage_unavailable(exc: BaseException) -> bool:
    """检查 SDK 显式原因链与隐式上下文；不把所有 RedisVL 错误都当断连。"""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (CheckpointUnavailable, RedisConnectionError, RedisTimeoutError)):
            return True
        exc = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return False
