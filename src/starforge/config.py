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
    # 单用户身份（记忆/画像/会话归属）。想换成别的身份改这里即可，不必动代码。
    user_id: str = "starforge"
    # API 鉴权 token：留空=不启用鉴权（本地裸跑）；非空=除 /health 外的请求需带
    # Authorization: Bearer <token>。公网/演示暴露时务必设置。
    api_token: str = ""
    # CORS 允许来源，逗号分隔；"*"=全放行（本地/演示默认）。
    cors_origins: str = "*"
    # 网页抓取超时（秒）。之前多源 403/timeout 让 eval 每题拖 15s+，默认收紧到 10。
    fetch_timeout: float = 10.0
    # 多用户认证：JWT 签名密钥 + token 有效期（秒）。auth_secret 必须设，否则登录不可用。
    auth_secret: str = ""
    auth_token_ttl: int = 86400  # 24h
    # 用户库位置（独立于记忆/画像库）
    users_db_path: str = "starforge_users.db"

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
