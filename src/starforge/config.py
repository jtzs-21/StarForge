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
    redis_cache_url: str = ""
    redis_checkpoint_url: str = ""
    redis_connect_timeout: float = Field(default=0.5, gt=0)
    redis_cache_timeout: float = Field(default=1.0, gt=0)
    redis_checkpoint_timeout: float = Field(default=3.0, gt=0)
    redis_retry_cooldown: float = Field(default=5.0, gt=0)
    redis_max_connections: int = Field(default=64, ge=1)
    redis_cache_namespace: str = Field(default="starforge:cache:v2", pattern=r"^[A-Za-z0-9:_-]+$")
    redis_cache_version: str = "1"
    cache_vector_dimensions: int = Field(default=1024, ge=1)
    search_lease_seconds: float = Field(default=60.0, ge=3)
    search_wait_seconds: float = Field(default=30.0, gt=0)
    redis_coordination_enabled: bool = True
    judge_api_key: str = ""
    judge_base_url: str = "https://api.xiaomimimo.com/v1"
    judge_model: str = "mimo-v2.6-flash"
    user_id: str = "starforge"
    api_token: str = ""
    cors_origins: str = "*"
    fetch_timeout: float = 10.0
    fetch_pdf_timeout: float = 30.0
    fetch_dns_timeout: float = 10.0
    fetch_connect_timeout: float = 3.0
    fetch_cloud_timeout_ms: int = 30000

    llm_timeout_read: float = 180.0
    llm_timeout_connect: float = 10.0

    answer_deadline_seconds: float = 300.0
    # 团队节点多久没产出就判卡死（秒）：流式出字/工具返回都会刷新它。
    team_idle_timeout_seconds: float = 180.0

    max_concurrent_asks: int = Field(default=8, ge=1)

    context_history_chars: int = Field(default=16000, ge=1000)
    context_summary_chars: int = Field(default=4000, ge=500)
    context_memory_chars: int = Field(default=12000, ge=1000)
    context_profile_chars: int = Field(default=2000, ge=200)
    context_handoff_chars: int = Field(default=8000, ge=1000)
    context_summary_trigger_chars: int = Field(default=24000, ge=2000)
    context_summary_input_chars: int = Field(default=32000, ge=8000)
    context_tool_trigger_tokens: int = Field(default=24000, ge=1000)

    # LangSmith 追踪：默认关。开启时只上传结构与时序，正文已被脱敏回调挡掉。
    langsmith_tracing: bool = False
    langsmith_project: str = "StarForge"

    checkpoint_ttl_minutes: int = 30 * 24 * 60
    checkpoint_keep_last: int = 2

    @property
    def cache_redis_url(self) -> str:
        return self.redis_cache_url or self.redis_url

    @property
    def checkpoint_redis_url(self) -> str:
        return self.redis_checkpoint_url or self.redis_url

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
