"""日志中间件 — 工具调用监控 + 模型前日志。

基于 LangChain 1.x 官方 AgentMiddleware API：
- @wrap_tool_call：拦截每次工具调用（记录参数、耗时、结果摘要）
- @before_model：每次模型调用前记录（消息数、时间）

通过 create_agent(..., middleware=[tool_monitor, log_model_call]) 挂载。
"""

import logging
import logging.handlers
import os
import time
from pathlib import Path
from typing import Callable

from langchain.agents.middleware import AgentState, before_model, wrap_tool_call
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

logger = logging.getLogger("starforge")
# 不冒泡到 root：否则同一条日志会被自己 handler 打一遍、又被 eval 里 logging.basicConfig
# 配的 root handler 冒泡再打一遍（终端两遍、格式还不一样）。关传播后只走自身 handler。
logger.propagate = False

# 测评录制侧信道：默认 None（不录制，生产零开销）。测评时设为一个 list，
# tool_monitor 每次调用工具时追加 (tool_name, args, elapsed)。
# 只影响"多记一条到 list"，不改变工具执行/返回，可用完即置回 None 恢复原状。
_trajectory_recorder: list | None = None


def set_trajectory_recorder(recorder: list | None) -> None:
    """打开/关闭轨迹录制。recorder 传 list 则开始录制，传 None 停止。"""
    global _trajectory_recorder
    _trajectory_recorder = recorder


if not logger.handlers:  # 只配置一次，避免重复 handler
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")  #年月日时分秒
    console = logging.StreamHandler()  # 控制台（启动服务的终端）
    console.setFormatter(fmt)
    logger.addHandler(console)
    try:  # 日志文件（项目根/logs/starforge.log），便于回溯。
        # 轮转：单文件到 5MB 自动滚动为 .1/.2/...（保留 5 份），防无限增长。
        log_dir = Path(__file__).resolve().parent.parent.parent.parent / "logs"
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / "starforge.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass


@wrap_tool_call
def tool_monitor(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
):
    """记录每次工具调用的参数、耗时、结果摘要（工具调用监控）。"""
    tool_name = request.tool_call["name"]
    args_preview = str(request.tool_call.get("args", {}))[:100]
    t0 = time.time()
    try:
        result = handler(request)
        elapsed = time.time() - t0
        content = result.content if hasattr(result, "content") else str(result)
        preview = str(content)[:80].replace("\n", " ")
        logger.info("[tool] %s | %s → %.2fs → %s...", tool_name, args_preview, elapsed, preview)
        if _trajectory_recorder is not None:
            _trajectory_recorder.append((tool_name, dict(request.tool_call.get("args", {})), round(elapsed, 3)))
        return result
    except Exception as exc:
        logger.error("[tool] %s | %s 调用异常: %s", tool_name, args_preview, exc)
        raise


def make_model_log(route: str):
    """工厂：生成带路由标签的模型调用前日志中间件。

    每个专家 agent 路由不同（research/teach/person/observe/data/memory_creator/memory_updater），
    用闭包携带 route，日志就能区分"是哪条路由触发的模型调用"，不再是一句无主的"调用模型"。
    名字带 route（name=f"model_log_{route}"）保证 LangChain 为其生成的中间件类名唯一。
    """

    @before_model(name=f"model_log_{route}")
    def _model_log(state: AgentState, runtime) -> None:
        msg_count = len(state.get("messages", []))
        logger.info("[model] %s 调用模型，当前 %d 条消息", route, msg_count)
        return None

    return _model_log


# 兼容别名：无路由信息时的默认标签（保持旧签名可 import）
log_model_call = make_model_log("agent")
