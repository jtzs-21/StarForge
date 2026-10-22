from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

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
    apihz_id: str = ""
    apihz_key: str = ""
    redis_url: str = "redis://localhost:6379"
    judge_api_key: str = ""
    judge_base_url: str = "https://api.xiaomimimo.com/v1"
    judge_model: str = "mimo-v2.6-flash"
    user_id: str = "starforge"
    api_token: str = ""
    cors_origins: str = "*"
    fetch_timeout: float = 10.0
    fetch_connect_timeout: float = 3.0
    # DNS 与连接分开：冷缓存下 science.nasa.gov 首次解析实测 7.5 秒，用 3 秒会把
    # 「解析慢」误判成「主机不可达」。域名不存在会立刻返回 NXDOMAIN，不会拖慢失败路径。
    fetch_dns_timeout: float = 10.0
    fetch_cloud_timeout_ms: int = 30000

    llm_timeout_read: float = 180.0
    llm_timeout_connect: float = 10.0
    llm_max_output_tokens: int = Field(8192, gt=0)
    max_tools_per_expert: int = Field(12, gt=0)
    tool_context_max_chars: int = Field(48000, gt=0)

    answer_deadline_seconds: float = Field(300.0, gt=0, allow_inf_nan=False)

    max_concurrent_asks: int = Field(8, gt=0)
    max_pending_asks: int = Field(64, gt=0)
    checkpoint_init_seconds: float = Field(3.0, gt=0, allow_inf_nan=False)
    memory_lookup_seconds: float = Field(2.0, gt=0, allow_inf_nan=False)
    route_lookup_seconds: float = Field(4.0, gt=0, allow_inf_nan=False)
    history_max_chars: int = Field(24000, gt=0)
    background_queue_size: int = Field(16, gt=0)
    # 评审只在「未通过」时把建议附到回答末尾（见 review_suffix），通过则完全不出现在前端。
    # 默认开启：research/teach/person 三类容易在事实与来源上出错，这笔调用的收益大于 2~3 秒等待。
    online_review: bool = True

    checkpoint_ttl_minutes: int = 30 * 24 * 60
    checkpoint_keep_last: int = 2

    def validate_web(self) -> list[str]:
        """Web 启动前的配置自检：核心必填缺失直接报错；可选能力缺失返回 warning 文案。"""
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
