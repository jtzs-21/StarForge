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
    deepseek_model: str = "deepseek-v4-flash"
    tavily_api_key: str = ""
    firecrawl_api_key: str = ""
    bocha_api_key: str = ""
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = ""
    milvus_uri: str = "http://localhost:19530"
    nasa_api_key: str = ""
    log_level: str = "INFO"
    redis_url: str = "redis://localhost:6379"
    # LLM-as-judge（测评回答质量用，独立于被测 agent 的 DeepSeek，避免自测偏好）
    # 用 MiMo-v2.5：支持关闭思考（thinking.type=disabled）+ response_format=json_object，
    # 能避免 GLM-5.3"永远思考→content 空/截断"导致的评分解析失败。
    judge_api_key: str = ""
    judge_base_url: str = "https://api.xiaomimimo.com/v1"
    judge_model: str = "mimo-v2.5"


settings = Settings()
