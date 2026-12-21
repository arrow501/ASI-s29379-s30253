"""Wspólna konfiguracja API pobierana z argumentów, środowiska i pliku .env."""

import re
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def validate_api_key(value: str) -> str:
    """Klucz przenośny między nagłówkiem HTTP, dotenv i env-file kontenera."""
    if not value.strip():
        raise ValueError("API_KEY must not be blank.")
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", value):
        raise ValueError(
            "API_KEY must be an unquoted ASCII token without whitespace (run setup_api_env.py)."
        )
    return value


class ApiSettings(BaseSettings):
    """Waliduje ustawienia bez wczytywania modelu i otwierania połączenia z bazą."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        frozen=True,
        hide_input_in_errors=True,
    )

    model_package_path: Path = Field(validation_alias="MODEL_PACKAGE_PATH")
    persistence_mode: Literal["disabled", "sql"] = Field(
        default="disabled", validation_alias="PERSISTENCE_MODE"
    )
    database_url: SecretStr | None = Field(
        default=None, validation_alias="DATABASE_URL", repr=False
    )
    api_key: SecretStr = Field(validation_alias="API_KEY", repr=False)
    port: int = Field(default=8000, ge=1, le=65535, validation_alias="PORT")

    @field_validator("model_package_path", mode="before")
    @classmethod
    def reject_blank_model_path(cls, value: object) -> object:
        """Odrzuca pustą ścieżkę zamiast interpretować ją jako bieżący katalog."""
        if isinstance(value, str) and not value.strip():
            raise ValueError("MODEL_PACKAGE_PATH must not be blank.")
        return value

    @field_validator("model_package_path")
    @classmethod
    def resolve_model_path(cls, value: Path) -> Path:
        """Wyznacza ścieżkę względem katalogu, z którego uruchomiono aplikację."""
        return value.expanduser().resolve()

    @field_validator("database_url", mode="before")
    @classmethod
    def validate_optional_secret(cls, value: object) -> object:
        """Traktuje pusty wpis jako brak i odrzuca same białe znaki."""
        secret = value.get_secret_value() if isinstance(value, SecretStr) else value
        if secret == "":
            return None
        if isinstance(secret, str) and not secret.strip():
            raise ValueError("Optional secret must not contain only whitespace.")
        return value

    @field_validator("api_key")
    @classmethod
    def require_api_key(cls, value: SecretStr) -> SecretStr:
        validate_api_key(value.get_secret_value())
        return value

    @field_validator("port", mode="before")
    @classmethod
    def reject_boolean_port(cls, value: object) -> object:
        """Nie interpretuje True jako portu 1."""
        if isinstance(value, bool):
            raise ValueError("PORT must be an integer.")
        return value

    @model_validator(mode="after")
    def require_database_for_sql(self) -> Self:
        """Wymaga adresu bazy wyłącznie w trybie sql; nie tworzy połączenia."""
        if self.persistence_mode == "sql" and self.database_url is None:
            raise ValueError("DATABASE_URL is required when PERSISTENCE_MODE=sql.")
        return self
