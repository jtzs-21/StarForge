"""总指挥一轮运行的上下文：记忆切片、记忆版开关、专家用过的工具、本轮用户。"""

from dataclasses import dataclass, field


@dataclass
class TeamContext:
    """随 `context=` 传给团队图、在工具与中间件里从 `runtime.context` 读出。"""

    memory_mode: bool = False
    memory_slice: str = ""
    used_tools: set = field(default_factory=set)
    # 个人记忆必须按用户隔离；专家是按名字预先构建的单例，只能随运行传进来。
    user_id: str = ""
    # 请求归属：专家图里的日志与追踪靠它挂回本轮。
    request_id: str = ""
    thread_id: str = ""
    profiles: list[dict] | None = None
    summary: str = ""
    conversation: tuple[str, ...] = ()
    generate_title: bool = False
    titles: list[str] = field(default_factory=list)
