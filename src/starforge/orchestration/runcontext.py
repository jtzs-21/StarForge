"""总指挥一轮运行的上下文：记忆切片、记忆版开关、专家用过的工具。"""

from dataclasses import dataclass, field


@dataclass
class TeamContext:
    """随 `context=` 传给团队图、在工具与中间件里从 `runtime.context` 读出。"""

    memory_mode: bool = False
    memory_slice: str = ""
    used_tools: set = field(default_factory=set)
