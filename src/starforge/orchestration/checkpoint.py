"""Commit checkpoints from completed HTTP turns."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import partial

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from starforge.core.coordination import current_thread_lease, finish_thread_write
from starforge.core.errors import CheckpointUnavailable
from starforge.orchestration.redis_checkpoint import is_deleted_head, publish_checkpoint, read_head

_turn = ContextVar("turn_checkpoint", default=None)
logger = logging.getLogger("starforge")


def defer_turn_effect(schedule: Callable[[], None]) -> None:
    """Register a nonblocking scheduler for a turn with a confirmed commit boundary."""
    if (stage := _turn.get()) is not None:
        stage.effects.append(schedule)


class _StagedTurn:
    def __init__(self, expected_head):
        self.expected_head = expected_head
        self.writes = []
        self.effects: list[Callable[[], None]] = []
        self.root = None

    def verify_final(self, config, values):
        if self.root is None:
            raise CheckpointUnavailable("本轮回答缺少最终检查点")
        checkpoint = self.root[1]
        channels = checkpoint["channel_values"]
        fields = ("request_id", "answer", "review_pass", "review_comment",
                  "session_title", "session_title_source")
        if ((config is not None and checkpoint["id"] != config["configurable"].get("checkpoint_id"))
                or any(channels.get(key, "") != values.get(key, "") for key in fields)):
            raise CheckpointUnavailable("本轮回答与最终检查点不符")


class TurnCheckpointer(BaseCheckpointSaver):
    """Preserve the normal saver API and stage the writes of an active HTTP turn."""

    def __init__(self, saver):
        super().__init__(serde=saver.serde)
        self.saver = saver
        self.get_tuple = saver.get_tuple
        self.list = saver.list
        self.put = saver.put
        self.put_writes = saver.put_writes
        self.delete_thread = saver.delete_thread
        self.alist = saver.alist
        self.adelete_thread = saver.adelete_thread
        self.get_next_version = saver.get_next_version
        self.get_delta_channel_history = saver.get_delta_channel_history
        self.aget_delta_channel_history = saver.aget_delta_channel_history

    @property
    def config_specs(self):
        return self.saver.config_specs

    async def aget_tuple(self, config):
        cfg = config["configurable"]
        if (isinstance(self.saver, AsyncRedisSaver) and not cfg.get("checkpoint_id")
                and not cfg.get("checkpoint_ns")):
            stage = _turn.get()
            head = stage.expected_head if stage is not None else await read_head(self.saver, cfg["thread_id"])
            if head is not None and is_deleted_head(head):
                return None
        return await self.saver.aget_tuple(config)

    async def aput(self, config, checkpoint, metadata, new_versions):
        args = (config, checkpoint, metadata, new_versions)
        stage = _turn.get()
        if stage is None:
            return await self.saver.aput(*args)
        if not config["configurable"].get("checkpoint_ns"):
            stage.root = args
        if stage.expected_head is None:
            stage.writes.append(partial(self.saver.aput, *args))
        return {"configurable": {**config["configurable"], "checkpoint_id": checkpoint["id"]}}

    async def aput_writes(self, config, writes, task_id, task_path=""):
        write = partial(self.saver.aput_writes, config, list(writes), task_id, task_path)
        stage = _turn.get()
        if stage is None:
            await write()
        elif stage.expected_head is None:
            stage.writes.append(write)


@asynccontextmanager
async def staged_turn(graph):
    # LangGraph's exit durability also saves partial checkpoints on errors and
    # cancellation. Keep those writes local until the graph reaches a normal exit.
    checkpointer = getattr(graph, "checkpointer", None)
    if not isinstance(checkpointer, TurnCheckpointer):
        yield None
        return
    saver = checkpointer.saver
    expected_head = None
    if isinstance(saver, AsyncRedisSaver):
        lease = current_thread_lease()
        if lease is None:
            raise CheckpointUnavailable("会话缺少写入租约")
        expected_head = await read_head(saver, lease.thread_id)
    stage = _StagedTurn(expected_head)
    token = _turn.set(stage)
    try:
        yield stage
    finally:
        _turn.reset(token)

    if stage.root is None:
        raise CheckpointUnavailable("本轮缺少可保存的最终检查点")
    if expected_head is not None:
        # Completed web turns are resumed only from the root snapshot. None
        # of its channels require delta replay or pending writes.
        await publish_checkpoint(saver, expected_head, stage.root)
    else:
        async def commit():
            for write in stage.writes:
                await write()

        await finish_thread_write(commit)

    for schedule in stage.effects:
        try:
            schedule()
        except Exception:
            logger.warning("会话已提交，后台更新调度失败", exc_info=True)
