from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# 把 .env 灌进 os.environ。
# 原因：pydantic-settings 只把 .env 读成 Settings 字段，而第三方库
# （langsmith、tavily 等）是去 os.environ 找环境变量的，看不见 .env 文件。
# 必须在实例化 Settings 前先 load_dotenv()，让两边都可见。
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    tavily_api_key: str = ""
    firecrawl_api_key: str = ""
    bocha_api_key: str = ""
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = ""
    milvus_uri: str = "http://localhost:19530"
    nasa_api_key: str = ""
    # 接口盒子（apihz.cn）万年历：取当日农历/节气/值日星宿。两个都要填才启用，
    # 在它后台菜单「个人资料」里取。留空时 get_date_info 工具返回失败哨兵，不抛。
    apihz_id: str = ""
    apihz_key: str = ""
    redis_url: str = "redis://localhost:6379"
    # LLM-as-judge（测评回答质量用，独立于被测 agent 的 DeepSeek，避免自测偏好）
    # 用 MiMo-v2.5：支持关闭思考（thinking.type=disabled）+ response_format=json_object，
    # 能避免 GLM-5.3"永远思考→content 空/截断"导致的评分解析失败。
    judge_api_key: str = ""
    judge_base_url: str = "https://api.xiaomimimo.com/v1"
    judge_model: str = "mimo-v2.5"
    # 单用户身份（记忆/画像/会话归属）。想换成别的身份改这里即可，不必动代码。
    user_id: str = "starforge"
    # API 鉴权 token：留空=不启用鉴权（本地裸跑）；非空=除 /health 外的请求需带
    # Authorization: Bearer <token>。公网/演示暴露时务必设置。
    api_token: str = ""   #防陌生脚本和爬虫烧你的模型/搜索配额。
    # CORS 允许来源，逗号分隔；"*"=全放行（本地/演示默认）。
    cors_origins: str = "*"
    # 网页抓取超时（秒）。之前多源 403/timeout 让 eval 每题拖 15s+，默认收紧到 10。
    fetch_timeout: float = 10.0
    # 连接阶段（DNS + TCP + TLS 握手）单独限时，比整体超时短得多。
    # 实测依据（2026-09-20 全量评测 9 题的 49 次抓取）：**慢的失败全在连接阶段** ——
    # 7 次 SSL 握手超时各耗 ~11s（就是被 fetch_timeout 卡到上限），而成功抓取的中位
    # 只有 3.6s、p90 6.8s。整体降到 5s 会把"慢但能成功"的页面一起打死（有 2 次成功
    # 耗时 >8s），所以只收紧这一段：它精准打掉那 7 次白等（约省 7% 总时长），
    # 不动读取预算。
    fetch_connect_timeout: float = 3.0
    # 服务端抓取（Firecrawl）的超时，毫秒 —— 本地抓不动时的兜底走这条路。
    # 比本地宽松：它要跑浏览器、可能要过反爬，慢是正常的；而这条只在本地失败后才走。
    fetch_cloud_timeout_ms: int = 30000

    # ── LLM 调用超时（秒）──
    # **不设的话走的是 OpenAI SDK 的默认值**：connect=5 / read=600 / write=600。
    # 那个 600 秒等于没有上限，而且**流式下 read 是按块计的** —— 连接只要还在慢慢吐字
    # 就永远不会触发。一个卡住的模型调用会一直占着位置（并行时占的是分支槽）。
    # 实测最长的单次生成约 33s（5306 token 的报告），所以 read 取 180s = 5 倍余量，
    # 既不会误杀正常的长报告，又把"卡住"从 10 分钟压到 3 分钟。
    llm_timeout_read: float = 180.0
    llm_timeout_connect: float = 10.0

    # **单轮回答**的墙钟上界（秒）。超时即中止本轮，已流出的正文保留、补一条提示。
    # 为什么单独需要它：`llm_timeout_read` 管的是**块与块之间的间隔**，管不了总时长 ——
    # 一个"每 60 秒吐一个字"的流式响应永远不会触发它。而一轮复合请求会串起
    # 总指挥 → 若干专家 → 合成 → 评审，每段各自都在预算内，加起来没有上界。
    # 取值依据：实测最长的复合题整轮约 64s、单次生成最长约 33s，300s ≈ 5 倍余量，
    # 只挡真正卡死的，不误杀正常长回答。
    answer_deadline_seconds: float = 300.0

    # 同时在跑的**回答轮数**上界（进程级）。超出的排队等待，不是丢弃。
    # 为什么按"轮"而不是按"次模型调用"：分支数被 MAX_SUBTASKS 夹死在 3，轮内的扇出
    # 本来就有界；没有上界的是**并发请求数** —— 每个请求都要调模型、打外部搜索，
    # 没人挡着。闸门放在请求入口最直接，而按轮计也正好是"一次问答占用的资源"。
    # 单用户下永远撞不到；它的意义是被脚本扫/多人同时用时有个封顶。
    max_concurrent_asks: int = 8

    # ── 会话检查点的保留策略（见 docs/changes/2026-09-20-会话检查点与缓存.md）──
    # 两件事配套：`aprune` 压**会话内部的**历史快照（会话永远不消失），
    # TTL 清**真废弃的**会话（30 天没碰过）。
    #
    # **只配 TTL 是不够的**：TTL 配 refresh_on_read 的话，天天用的会话永远不过期，
    # 也就永远治不了它的无界增长 —— 实测一轮 `你好` 就写 164 个键，
    # 同一个会话聊一个月能到几万。而 `aprune(keep_latest)` 把两轮 327 键压到 18 键
    # （-94.5%），且**不影响接着聊**（实测：压完第二轮仍记得第一轮说的名字）。
    checkpoint_ttl_minutes: int = 30 * 24 * 60
    # 每个命名空间保留的检查点数。**必须实测着定**：一轮只给每个命名空间攒几个检查点，
    # 额度给大了等于没压。同一份 3 轮会话实测（不压 496 键）：
    #
    #   keep_last=1 → 26 键（-94.8%）   keep_last=3 → 203 键（-59%）
    #   keep_last=2 → 89 键（-82%）     keep_last=5 → 306 键（-38%）
    #   keep_last=10 → 无变化（额度用不满，"压了"和"没压"一模一样）
    #
    # 取 2：功能上 1 就够（我们不用 `interrupt(`、也不会中途恢复，实测 keep_last=1
    # 压完第二轮仍记得第一轮说的名字），多留一档是余量。社区建议的 `max(10, ...)`
    # 是冲着 HITL 去的，那条约束对我们不成立。
    checkpoint_keep_last: int = 2

    def validate_web(self) -> list[str]:
        """Web 启动前的配置自检：核心必填缺失直接报错；可选能力缺失返回 warning 文案。

        只在启动 Web（uvicorn）时调用——测评 mock / CLI import 不触发，避免误伤。
        """
        if not self.deepseek_api_key:
            raise RuntimeError(
                "缺少 DEEPSEEK_API_KEY：请在 .env 配置 DeepSeek 密钥后启动（.env.example 有模板）。"
            )
        warnings = []
        if not (self.tavily_api_key or self.firecrawl_api_key or self.bocha_api_key):
            warnings.append("未配置搜索密钥（TAVILY/FIRECRAWL/BOCHA 均空）——联网搜索不可用，仅记忆/本地工具可回答。")
        if not self.embedding_api_key:
            warnings.append("未配置 EMBEDDING_API_KEY——长期记忆的向量写入/检索不可用（问答会走联网兜底）。")
        return warnings


settings = Settings()
