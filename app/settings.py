"""Application settings loaded from .env and environment variables."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path.cwd().resolve()
_ENV_FILE = PROJECT_ROOT / ".env"


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE) if _ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    login_pwd: str | None = None
    resend_api_key: str | None = None
    resend_from_email: str = "Quant Trade <onboarding@resend.dev>"
    host: str = "0.0.0.0"
    port: int = 8000
    database_path: Path = Field(default_factory=lambda: PROJECT_ROOT / "data.db")

    @property
    def project_root(self) -> Path:
        return Path.cwd().resolve()

    @property
    def sqlite_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.database_path.resolve()}"

    @property
    def effective_login_pwd(self) -> str | None:
        pwd = (self.login_pwd or "").strip()
        return pwd or None

    @property
    def effective_resend_api_key(self) -> str | None:
        key = (self.resend_api_key or "").strip()
        return key or None

    @property
    def effective_resend_from_email(self) -> str:
        sender = (self.resend_from_email or "").strip()
        return sender or "Quant Trade <onboarding@resend.dev>"


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()
