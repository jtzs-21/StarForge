"""Commit checkpoints from completed HTTP turns."""

import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import partial

from langgraph.checkpoint.base import BaseCheckpointSaver

from starforge.core.coordination import finish_thread_write
from starforge.core.errors import CheckpointUnavailable

logger = logging.getLogger(__name__)
_turn_writes = ContextVar("turn_checkpoint_writes", default=None)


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
        self.aget_tuple = saver.aget_tuple
        self.alist = saver.alist
        self.adelete_thread = saver.adelete_thread
        self.get_next_version = saver.get_next_version
        self.get_delta_channel_history = saver.get_delta_channel_history
        self.aget_delta_channel_history = saver.aget_delta_channel_history

    @property
    def config_specs(self):
        return self.saver.config_specs

    async def aput(self, config, checkpoint, metadata, new_versions):
        write = partial(self.saver.aput, config, checkpoint, metadata, new_versions)
        writes = _turn_writes.get()
        if writes is None:
            return await write()
        writes.append(write)
        return {"configurable": {**config["configurable"], "checkpoint_id": checkpoint["id"]}}

    async def aput_writes(self, config, writes, task_id, task_path=""):
        write = partial(self.saver.aput_writes, config, list(writes), task_id, task_path)
        staged = _turn_writes.get()
        if staged is None:
            await write()
        else:
            staged.append(write)


@asynccontextmanager
async def staged_turn(graph):
    # LangGraph's exit durability also saves partial checkpoints on errors and
    # cancellation. Keep those writes local until the graph reaches a normal exit.
    if not isinstance(getattr(graph, "checkpointer", None), TurnCheckpointer):
        yield
        return
    writes = []
    token = _turn_writes.set(writes)
    try:
        yield
    finally:
        _turn_writes.reset(token)

    async def commit():
        for write in writes:
            await write()

    try:
        await finish_thread_write(commit)
    except Exception as exc:
        logger.warning("保存会话检查点失败", exc_info=True)
        raise CheckpointUnavailable("会话存储暂不可用，请稍后重试") from exc
