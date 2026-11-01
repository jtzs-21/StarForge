from dotenv import load_dotenv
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
    # 缓存专用 Redis。留空 = 复用 `redis_url`，此时缓存与 LangGraph 的会话检查点
    # **同实例**：淘汰策略是实例级的，两者会抢同一份内存（见 cache.py 的淘汰策略自检）。
    cache_redis_url: str = ""
    judge_api_key: str = ""
    judge_base_url: str = "https://api.xiaomimimo.com/v1"
    judge_model: str = "mimo-v2.6-flash"
    user_id: str = "starforge"
    api_token: str = ""
    cors_origins: str = "*"
    fetch_timeout: float = 10.0
    fetch_dns_timeout: float = 10.0
    fetch_connect_timeout: float = 3.0
    fetch_cloud_timeout_ms: int = 30000

    llm_timeout_read: float = 180.0
    llm_timeout_connect: float = 10.0

    answer_deadline_seconds: float = 300.0

    max_concurrent_asks: int = 8

    checkpoint_ttl_minutes: int = 30 * 24 * 60
    checkpoint_keep_last: int = 2

    def cache_url(self) -> str:
        """缓存连哪个 Redis：配了 `CACHE_REDIS_URL` 就用它，否则复用主实例。"""
        return (self.cache_redis_url or self.redis_url or "").strip()

    def cache_redis_is_isolated(self) -> bool:
        """缓存是否跑在独立实例上（决定淘汰策略能不能直接设 `volatile-lru`）。"""
        return bool(self.cache_redis_url.strip())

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
