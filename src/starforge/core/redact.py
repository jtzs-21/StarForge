"""日志与工具错误的凭据脱敏。"""

import re

from starforge.config import settings


_QUERY_SECRET = re.compile(r"(?i)(api[_-]?key|access[_-]?token|token|password|secret)([\"']?\s*[=:]\s*[\"']?)([^&\s\"'<>]+)")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_USERINFO = re.compile(r"(https?://)[^/@\s]+:[^/@\s]+@", re.I)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]|\N{LINE SEPARATOR}|\N{PARAGRAPH SEPARATOR}")


def redact(value, *, single_line: bool = False) -> str:
    """移除配置凭据、URL 密码、认证头与日志控制字符。"""
    text = str(value)
    for name, secret in settings.model_dump().items():
        if isinstance(secret, str) and secret and (name.endswith("_key") or name.endswith("_token")):
            text = text.replace(secret, "[REDACTED]")
    text = _QUERY_SECRET.sub(r"\1\2[REDACTED]", text)
    text = _BEARER.sub("Bearer [REDACTED]", text)
    text = _USERINFO.sub(r"\1[REDACTED]@", text)
    return _CONTROL.sub(" ", text) if single_line else text
