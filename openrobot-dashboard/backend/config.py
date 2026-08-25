from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    upstream_base: str = "https://api.openroboto.ai"
    cache_ttl_seconds: float = 20.0
    request_timeout: float = 30.0
    champion_margin_default: float = 0.01
    cors_origins: list[str] = [
        "http://localhost:5297",
        "http://127.0.0.1:5297",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]

    class Config:
        env_prefix = "OR_DASH_"


settings = Settings()
