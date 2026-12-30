from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# LangChain/LangSmith also read configuration directly from process environment.
load_dotenv(Path.cwd() / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    app_name: str = "HelpDesk AI — 企业知识问答与智能工单助手"
    environment: Literal["development", "test", "production"] = "development"
    secret_key: str = "development-only-secret-key-change-me"
    access_token_expire_minutes: int = 480
    database_path: Path = Path("data/business.db")
    checkpoint_path: Path = Path("data/checkpoints.db")

    admin_username: str = "admin"
    admin_password: str = "admin123"

    chat_provider: Literal["demo", "openai", "deepseek"] = "demo"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_chat_model: str = "gpt-5-mini"
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_chat_model: str = "deepseek-v4-flash"

    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "enterprise-knowledge-agent"

    embedding_provider: Literal["hash", "openai"] = "hash"
    openai_embedding_model: str = "text-embedding-3-small"
    hash_embedding_dimensions: int = Field(default=384, ge=64, le=4096)

    top_k: int = Field(default=5, ge=1, le=10)
    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    seed_documents: bool = True
    host: str = "0.0.0.0"
    port: int = 8080

    def ensure_directories(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
