"""日志中间件 — 工具调用监控 + 模型前日志。

基于 LangChain 1.x 官方 AgentMiddleware API：
- @wrap_tool_call：拦截每次工具调用（记录参数、耗时、结果摘要）
- @before_model：每次模型调用前记录（消息数、时间）

通过 create_agent(..., middleware=[tool_monitor, log_model_call]) 挂载。
"""

import logging
import os
import time
from pathlib import Path
from typing import Callable

from langchain.agents.middleware import AgentState, before_model, wrap_tool_call
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

logger = logging.getLogger("starforge")
if not logger.handlers:  # 只配置一次，避免重复 handler
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")  #年月日时分秒
    console = logging.StreamHandler()  # 控制台（启动服务的终端）
    console.setFormatter(fmt)
    logger.addHandler(console)
    try:  # 日志文件（项目根/logs/starforge.log），便于回溯
        log_dir = Path(__file__).resolve().parent.parent.parent.parent / "logs"
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(log_dir / "starforge.log", encoding="utf-8")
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
        return result
    except Exception as exc:
        logger.error("[tool] %s | %s 调用异常: %s", tool_name, args_preview, exc)
        raise


@before_model
def log_model_call(state: AgentState, runtime) -> None:
    """模型调用前日志：记录当前消息数和时间。"""
    msg_count = len(state.get("messages", []))
    logger.info("[model] 调用模型，当前 %d 条消息", msg_count)
    return None
