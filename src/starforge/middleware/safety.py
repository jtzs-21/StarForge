"""安全中间件 — 工具调用前置检查 + 操作审计。"""

import ipaddress
import logging
import time
from urllib.parse import urlparse

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from starforge.core.redact import redact

logger = logging.getLogger("starforge")

ALLOWED_PROTOCOLS = {"http", "https"}
BLOCKED_PROTOCOLS = {"file", "ftp", "javascript", "data", "gopher", "dict"}
BLOCKED_KEYWORDS: list[str] = []


def _is_internal_host(host: str) -> bool:
    """判断 host 是否指向内网/本机（SSRF 防护）。"""
    if not host:
        return True
    if host in ("localhost", "0.0.0.0", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        pass
    bare = host.split(":")[0]
    if bare:
        try:
            ip = ipaddress.ip_address(bare)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return True
        except ValueError:
            pass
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
    if _is_internal_host(host) or any(k in host.lower() for k in (
            "internal", "localhost", "metadata.google", "host.docker")):
        return f"URL 指向内网地址 {host}（SSRF 防护拦截）"
    return None


def blocked_message(reason: str, tool_call_id: str) -> ToolMessage:
    """构造"被拦截"的 ToolMessage。"""
    return ToolMessage(content=f"[安全拦截] {redact(reason)}", tool_call_id=tool_call_id)


class _SafetyMiddleware(AgentMiddleware):
    """工具调用前置检查（拦截违规）+ 操作审计。"""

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
                    tool_name, redact(args, single_line=True)[:100], elapsed,
                    redact(content, single_line=True)[:80])

    def _blocked(self, request: ToolCallRequest) -> ToolMessage | None:
        tool_name, reason = self._pre(request)
        if not reason:
            return None
        logger.warning("[safety] 拦截 %s | %s", tool_name, reason)
        message = blocked_message(reason, request.tool_call["id"])
        from starforge.middleware.logger import emit_progress
        emit_progress({"progress": "tool_result", "name": tool_name,
                       "tool_call_id": request.tool_call["id"], "ok": False,
                       "content": message.content})
        return message

    def wrap_tool_call(self, request, handler):
        if (blocked := self._blocked(request)) is not None:
            return blocked
        t0 = time.perf_counter()
        result = handler(request)
        self._audit(request, result, time.perf_counter() - t0)
        return result

    async def awrap_tool_call(self, request, handler):
        if (blocked := self._blocked(request)) is not None:
            return blocked
        t0 = time.perf_counter()
        result = await handler(request)
        self._audit(request, result, time.perf_counter() - t0)
        return result


safety_middleware = _SafetyMiddleware()
