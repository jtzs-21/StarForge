from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"
    tavily_api_key: str = ""
    firecrawl_api_key: str = ""
    bocha_api_key: str = ""
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = ""
    milvus_uri: str = "http://localhost:19530"
    nasa_api_key: str = ""
    max_queries: int = 5
    log_level: str = "INFO"
    redis_url: str = "redis://localhost:6379"
    # LLM-as-judge（测评回答质量用，智谱 GLM，独立于被测 agent 的 DeepSeek，避免自测偏好）
    judge_api_key: str = ""
    judge_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    judge_model: str = "glm-5.3-flash"


settings = Settings()
