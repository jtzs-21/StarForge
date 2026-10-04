"""日志中间件 — 工具调用监控 + 模型调用日志（消息数与耗时）。

基于 LangChain 1.x 官方 AgentMiddleware API：
- wrap_tool_call：拦截每次工具调用（记录参数、耗时、结果摘要；同步/异步各一份）
- `make_model_log` 的类中间件：`before_model` 记消息数，
  `wrap_model_call`/`awrap_model_call` 内计时并打 `[timing] llm <route>`
  （起止必须同一调用栈 —— before/after 是各自独立 context 的图节点）

通过 create_agent(..., middleware=[safety_middleware, tool_monitor, make_model_log(route)]) 挂载。
"""

import logging
import logging.handlers
import os
import re
import time
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware, AgentState, after_model, before_model
from langgraph.prebuilt.tool_node import ToolCallRequest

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


def safe_thread(thread_id: str) -> str:
    """thread_id 是**客户端可控**的 —— 直接拼日志能伪造换行/`]` 伪造行、
    还会破坏 `[thread=...]` 的解析。只留安全字符并限长：
    格式破坏与日志注入一次解决（bench 的 `bench-07` 全字符合法，不受影响）。
    """
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", thread_id)[:64] or "-"


def timing_prefix(request_id: str, thread_id: str) -> str:
    """`[timing][request=<uuid>][thread=<safe>]` —— 分段日志的请求归属。

    - `request_id`：**服务端生成的 UUID**，每请求唯一 —— 生产环境同一会话
      连续多轮共用 thread_id，靠它才能分开（bench 每轮新建 thread 只是巧合）。
      服务端生成 = 客户端伪造不了。
    - `thread_id`：会话 id，**经 `safe_thread` 消毒**后入行 —— bench 按它过滤
      （它控制 thread 唯一）。
    - 两键都缺时退回裸 `[timing]`：外部直调/旧 checkpoint 不该让打点失效，
      只是按键过滤的消费方会跳过（宁缺勿混）。
    """
    out = "[timing]"
    if request_id:
        out += f"[request={request_id}]"
    if thread_id:
        out += f"[thread={safe_thread(thread_id)}]"
    return out


def state_ids(state) -> tuple[str, str]:
    """从状态里取 (request_id, thread_id)。dict 形态的 Team/Worker state 与
    Pydantic 的 AgentState 两种形状都会传进来（同 `_hist_field` 的理由）。"""
    if isinstance(state, dict):
        return str(state.get("request_id") or ""), str(state.get("thread_id") or "")
    return str(getattr(state, "request_id", "") or ""), \
        str(getattr(state, "thread_id", "") or "")


if not logger.handlers:  # 只配置一次，避免重复 handler
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")  #年月日时分秒
    console = logging.StreamHandler()  # 控制台（启动服务的终端）
    console.setFormatter(fmt)
    logger.addHandler(console)
    try:  # 日志文件（项目根/data/logs/starforge.log），便于回溯。
        # 轮转：单文件到 5MB 自动滚动为 .1/.2/...（保留 5 份），防无限增长。
        # 本文件在 src/starforge/middleware/，故上溯四级到项目根。
        log_dir = Path(__file__).resolve().parents[3] / "data" / "logs"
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


def emit_progress(event: dict) -> None:
    """往流里推一条**进度事件**（`stream_mode="custom"`）。

    **为什么显式发，而不是从消息流里推断**（改前就是推断的）：进度原先靠"这条
    `AIMessageChunk` 的 `tool_call_chunks` 里有个工具名"推出来，而**归属靠命名空间判** ——
    多部分改成并行之后，并行分支的命名空间里没有专家名（LangGraph 给并发子调用的是
    任务序号，实测 `('team','1')`），于是两位专家跑了 90 秒、用户**一句反馈都没有**
    （实测 98.5 秒空白）。显式发事件与路径形状无关，那类失效从结构上不会再出现。

    **不在图里跑时静默跳过**：工具与中间件在单测里会被直接调用（没有流上下文），
    在那里取 `get_stream_writer()` 会抛。
    """
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()(event)
    except Exception:
        pass


class _ToolMonitor(AgentMiddleware):
    """记录每次工具调用的参数、耗时、结果摘要（工具调用监控）。

    **同步与异步两个钩子都实现**，共用 `_record`。同一个专家有两条调用路径（串行的
    总指挥走库的同步 `agent.invoke`，并行的多部分走 `ainvoke`），只实现同步那个的话，
    异步那条路的工具监控会整个失效 —— 而它正是评测读工具轨迹的地方
    （`set_trajectory_recorder`）。
    """

    # 进度事件里带的正文上限。只为了给 `_tool_summary` 数搜索结果条数、判失败与否，
    # 不需要全文（搜索结果动辄几 KB，整段塞进事件是白花带宽）。
    _CONTENT_LIMIT = 2000

    def _start(self, request: ToolCallRequest) -> None:
        emit_progress({"progress": "tool_start", "name": request.tool_call["name"]})

    def _record(self, request: ToolCallRequest, result, elapsed: float) -> None:
        tool_name = request.tool_call["name"]
        content = result.content if hasattr(result, "content") else str(result)
        preview = str(content)[:80].replace("\n", " ")
        logger.info("[tool] %s | %s → %.2fs → %s...", tool_name,
                    str(request.tool_call.get("args", {}))[:100], elapsed, preview)
        if _trajectory_recorder is not None:
            _trajectory_recorder.append(
                (tool_name, dict(request.tool_call.get("args", {})), round(elapsed, 3)))
        # 进度帧只交**原始素材**（工具名 + 结果正文），不判成败、不算摘要：
        # `ok` 是 `tools.contract.is_failure` 的职责，摘要（"找到 N 条资料"）也由流式层
        # 从正文里算 —— 判据与展示都只该有一处，放这里会变成两份实现。
        # 耗时同理不由这里给：流式层报的是"这一批从派发到最后一个返回"的墙钟时间，
        # 而不是单次调用时长（并行的一批各算各的会被加总误报）。
        emit_progress({"progress": "tool_result", "name": tool_name,
                       "content": str(content)[:self._CONTENT_LIMIT]})

    def _failed(self, request: ToolCallRequest, exc: Exception) -> None:
        logger.error("[tool] %s | %s 调用异常: %s", request.tool_call["name"],
                     str(request.tool_call.get("args", {}))[:100], exc)

    def wrap_tool_call(self, request, handler):
        self._start(request)
        t0 = time.time()
        try:
            result = handler(request)
        except Exception as exc:
            self._failed(request, exc)
            raise
        self._record(request, result, time.time() - t0)
        return result

    async def awrap_tool_call(self, request, handler):
        self._start(request)
        t0 = time.time()
        try:
            result = await handler(request)
        except Exception as exc:
            self._failed(request, exc)
            raise
        self._record(request, result, time.time() - t0)
        return result


tool_monitor = _ToolMonitor()


def usage_line(message) -> str | None:
    """从一条模型响应里取出"用量 + 前缀缓存命中"这一行；取不到返回 None。

    抽成纯函数是为了可测（`@after_model` 装饰后拿到的是中间件对象，不能直接调用）
    —— 与 `safety.blocked_message()` 同一做法。

    **两种用量形状都要读**（这是我踩过的 bug）：非流式（`ainvoke`）放在
    `response_metadata["token_usage"]`；**流式（`astream`，也就是用户实际走的那条路）
    只放在 `usage_metadata`**。一开始只读前者，本机直调 agent 时日志正常，
    一上服务器就永远是空的 —— 而"用量可观测"恰恰是为了看真实流量。
    """
    um = getattr(message, "usage_metadata", None) or {}
    if um:
        prompt = um.get("input_tokens") or 0
        hit = (um.get("input_token_details") or {}).get("cache_read") or 0
        out = um.get("output_tokens") or 0
    else:
        usage = (getattr(message, "response_metadata", None) or {}).get("token_usage") or {}
        prompt = usage.get("prompt_tokens") or 0
        hit = usage.get("prompt_cache_hit_tokens") or 0
        out = usage.get("completion_tokens") or 0
    if not prompt:
        return None
    return (f"[usage] 输入 {prompt} tok，前缀缓存命中 {hit}（{hit / prompt * 100:.0f}%），"
            f"输出 {out} tok")


@after_model(name="usage_log")
def usage_log(state: AgentState, runtime) -> None:
    """记录每次模型调用的 token 用量，**特别是前缀缓存命中数**（只记日志，不改行为）。

    为什么值得单独记：计划里写着"缓存收益的声明必须先测再说"，而合成探针**不可靠** ——
    实测 255 token 的 prompt 达不到缓存的最小块粒度，换题时"可变内容放 system 里"
    与"system 固定"两种写法都是 0 命中，量不出差别。只有真实流量的数字能判断
    该不该重构提示词顺序（结论：实测命中约 71%，不该动）。

    拿不到用量就静默跳过 —— 换模型/换 provider 时不该因为这个日志把请求搞挂。
    """
    msgs = state.get("messages") or []
    if not msgs:
        return None
    line = usage_line(msgs[-1])
    if line:
        logger.info("%s", line)
    return None


def make_model_log(route: str):
    """工厂：生成带路由标签的模型调用日志中间件（before 记消息数，after 记耗时）。

    每个专家 agent 路由不同（research/teach/person/observe/data/memory_creator/memory_updater），
    用闭包携带 route，日志就能区分"是哪条路由触发的模型调用"，不再是一句无主的"调用模型"。
    名字带 route（name=f"model_log_{route}"）保证 LangChain 为其生成的中间件类名唯一。

    **`[timing] llm <route>` 是归因链的最后一块**：主图节点有 [timing]、
    工具批有 tool_time、首字有服务端 TTFT，唯独"专家/总指挥每次模型调用花多久"
    没有 —— 而 supervisor 首次路由与专家首轮调用正卡在首字前的关键路径上。

    **计时放 wrap_model_call 而不是 before/after 两个节点**：LangGraph 每个
    钩子节点是独立 context 的 Task，before 里 set 的 ContextVar 到不了 after
    节点（实测 after 拿到的永远是 default），起止时间必须在**同一个调用栈**里；
    wrap 的同步/异步两版都要实现，否则异步那条路整个不生效（`_TeamContext` 同款教训）。
    """

    class _ModelLog(AgentMiddleware):
        name = f"model_log_{route}"

        def before_model(self, state: AgentState, runtime) -> None:
            msg_count = len(state.get("messages", []))
            logger.info("[model] %s 调用模型，当前 %d 条消息", route, msg_count)
            return None

        def wrap_model_call(self, request, handler):
            t0 = time.monotonic()
            try:
                return handler(request)
            finally:
                # finally：异常返回的调用也计时（失败耗时同样是归因数据）
                rid, tid = state_ids(request.state)
                logger.info("%s llm %s %.2fs",
                            timing_prefix(rid, tid), route, time.monotonic() - t0)

        async def awrap_model_call(self, request, handler):
            t0 = time.monotonic()
            try:
                return await handler(request)
            finally:
                rid, tid = state_ids(request.state)
                logger.info("%s llm %s %.2fs",
                            timing_prefix(rid, tid), route, time.monotonic() - t0)

    return _ModelLog()
