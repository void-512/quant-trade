"""Application settings loaded from .env and environment variables."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path.cwd().resolve()
_ENV_FILE = PROJECT_ROOT / ".env"


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE) if _ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    iq_api_key: str | None = None
    questrade_account_id: str | None = None
    login_pwd: str | None = None
    default_nav_usd: float = 2102.60
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def project_root(self) -> Path:
        return Path.cwd().resolve()

    @property
    def database_path(self) -> Path:
        return self.project_root / "app" / "database" / "quant_trade.db"

    @property
    def sqlite_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.database_path}"

    @property
    def effective_refresh_token(self) -> str | None:
        tok = (self.iq_api_key or "").strip()
        return tok or None

    @property
    def effective_account_id(self) -> str | None:
        acc = (self.questrade_account_id or "").strip()
        return acc or None

    @property
    def effective_login_pwd(self) -> str | None:
        pwd = (self.login_pwd or "").strip()
        return pwd or None


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()
