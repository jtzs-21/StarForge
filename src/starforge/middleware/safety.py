"""安全中间件 — 工具调用前置检查 + 操作审计。

基于 LangChain AgentMiddleware 的 wrap_tool_call 钩子（同步/异步各一份）。检查通过
才执行工具，违规直接返回拦截的 ToolMessage（不让工具真正运行），并记录审计日志。
审计日志（audit log）是安全监控的"留痕"——记录"agent 在什么时候、执行了什么工具操作、结果如何"，供事后追溯和审查

默认检查规则：
- fetch_web_page：URL 协议白名单（http/https）+ SSRF 防护（拦内网/本机地址）
- search_web：敏感词钩子（BLOCKED_KEYWORDS 为空列表时关闭，可扩展）
"""

import ipaddress
import logging
import time
from urllib.parse import urlparse

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

logger = logging.getLogger("starforge")

# 允许抓取的协议白名单（SSRF/危险协议防护）
ALLOWED_PROTOCOLS = {"http", "https"}
# 明确禁止的协议
BLOCKED_PROTOCOLS = {"file", "ftp", "javascript", "data", "gopher", "dict"}
# search_web 敏感词（空列表=关闭；加词如 "非法内容" 后命中即拦截）
BLOCKED_KEYWORDS: list[str] = []


def _is_internal_host(host: str) -> bool:
    """判断 host 是否指向内网/本机（SSRF 防护）。"""
    if not host:
        # urlparse 对 "http://::1/admin" 会因冒号歧义把 hostname 解析成空 → 此路必拦
        return True
    if host in ("localhost", "0.0.0.0", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        pass
    # 无端口裸 host（urlparse 已剥端口）；补 "::1" 这类带方括号解析出的地址判定
    bare = host.split(":")[0]
    if bare:
        try:
            ip = ipaddress.ip_address(bare)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return True
        except ValueError:
            pass
    # .internal/.local/.lan 后缀 + 常见云元数据/容器内部域名
    return host.endswith((".local", ".internal", ".lan")) or host in (
        "host.docker.internal",
        "metadata.google.internal",
    )


def _check_url(url: str) -> str | None:
    """URL 安全检查，返回违规原因；安全返回 None。"""
    try:
        parsed = urlparse(url)
    except Exception:
        return f"URL 无法解析: {url}"
    if not parsed.scheme:
        return f"URL 缺少协议: {url}"
    if parsed.scheme in BLOCKED_PROTOCOLS:
        return f"协议 {parsed.scheme}:// 被禁止"
    if parsed.scheme not in ALLOWED_PROTOCOLS:
        return f"协议 {parsed.scheme}:// 不在白名单（仅允许 http/https）"
    host = parsed.hostname or ""
    # SSRF 双重防线：内网/本机/IP/云元数据域名必拦；主机名含 "internal/localhost/metadata"
    # 等内网字样（如 internal.host）也拦——即使不在 .internal 结尾。
    if _is_internal_host(host) or any(k in host.lower() for k in (
            "internal", "localhost", "metadata.google", "host.docker")):
        return f"URL 指向内网地址 {host}（SSRF 防护拦截）"
    return None


def blocked_message(reason: str, tool_call_id: str) -> ToolMessage:
    """构造"被拦截"的 ToolMessage。

    **不要给它设 name 字段**：name 为 None 即视为"这个工具没真正跑过"。
    被拦下的调用显然没有取到任何数据，设了 name 就会被下游当成一次生效的
    工具调用。这条契约有单测钉住，见 tests/test_safety.py。
    """
    return ToolMessage(content=f"[安全拦截] {reason}", tool_call_id=tool_call_id)


class _SafetyMiddleware(AgentMiddleware):
    """工具调用前置检查（拦截违规）+ 操作审计。

    **同步与异步两个钩子都实现**，共用下面 `_pre` / `_audit` 两份逻辑。这不是可有可无
    的对称：同一个专家会被**两条路径**调到 —— 串行的总指挥那条路走库的 `call_agent`
    （同步 `agent.invoke`），并行的多部分那条路走 `ainvoke`。只实现同步钩子的话，
    异步那条路会直接抛 `awrap_tool_call is not available`，而**检查根本没跑**。
    """

    def _pre(self, request: ToolCallRequest) -> tuple[str, str | None]:
        """前置检查。返回 `(工具名, 拦截原因或 None)`。"""
        tool_name = request.tool_call["name"]
        args = request.tool_call.get("args", {})
        reason = None
        if tool_name == "fetch_web_page":
            reason = _check_url(args.get("url", ""))
        elif tool_name == "search_web" and BLOCKED_KEYWORDS:
            query = args.get("query", "")
            hit = next((w for w in BLOCKED_KEYWORDS if w in query), None)
            if hit:
                reason = f"搜索词含敏感内容: {hit}"
        return tool_name, reason

    def _audit(self, request: ToolCallRequest, result, elapsed: float) -> None:
        tool_name = request.tool_call["name"]
        args = request.tool_call.get("args", {})
        content = result.content if hasattr(result, "content") else str(result)
        logger.info("[audit] %s | args=%s → %.2fs → %s...",
                    tool_name, str(args)[:100], elapsed, str(content)[:80])

    def _blocked(self, request: ToolCallRequest) -> ToolMessage | None:
        tool_name, reason = self._pre(request)
        if not reason:
            return None
        logger.warning("[safety] 拦截 %s | %s", tool_name, reason)
        return blocked_message(reason, request.tool_call["id"])

    def wrap_tool_call(self, request, handler):
        if (blocked := self._blocked(request)) is not None:
            return blocked
        t0 = time.time()
        result = handler(request)
        self._audit(request, result, time.time() - t0)
        return result

    async def awrap_tool_call(self, request, handler):
        if (blocked := self._blocked(request)) is not None:
            return blocked
        t0 = time.time()
        result = await handler(request)
        self._audit(request, result, time.time() - t0)
        return result


safety_middleware = _SafetyMiddleware()
