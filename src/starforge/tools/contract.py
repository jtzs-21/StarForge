"""工具失败契约：所有工具失败时返回同一形态，让"失败"可被确定性识别。

**为什么需要**：工具的失败原先靠各自的措辞和框架行为表达——
`search_web` 返回"搜索失败：…"，而 `nasa_apod` 没有 try/except，异常由
LangChain 的 ToolNode 转成它自己版本的错误文本。后果是**失败仍算作证据**：

  搜索全挂 → 工具确实被"调用"过 → 证据门控放行 → 模型编造的来源落库。
  这恰好是门控最该拦住的那一种（假来源）。

判定依赖框架的错误文本格式也不牢靠（版本一变就失效），所以把失败收敛成
一个显式哨兵：工具自己返回它，`evidence` 只认它。不猜、不匹配框架措辞。
"""

FAILURE_PREFIX = "【工具失败】"


def tool_failure(kind: str, exc: Exception | str, hint: str = "") -> str:
    """工具失败时的统一返回。

    hint 是给模型的行动建议（如"请基于已知知识回答，不要编造"），
    与失败标记分开：标记供代码判定，建议供模型阅读。
    """
    detail = str(exc).strip() or "未知错误"
    text = f"{FAILURE_PREFIX}{kind}失败：{detail}"
    return f"{text}。{hint}" if hint else text


def is_failure(content: str) -> bool:
    """工具结果是否为失败。只认本模块的哨兵——所有工具都走 tool_failure。"""
    return (content or "").lstrip().startswith(FAILURE_PREFIX)
