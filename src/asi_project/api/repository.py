"""Kontrakt zapisu predykcji i implementacja disabled bez dostępu do bazy."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from asi_project.api.settings import ApiSettings


@dataclass(frozen=True)
class PredictionRecord:
    """Przenosi zwalidowane wejście i wynik do repository, bez szczegółów SQL."""

    input_payload: dict[str, object]
    prediction: Literal["yes", "no"]
    probability_positive: float
    model_version: str
    request_id: str | None = None


class PersistenceError(RuntimeError):
    """Sygnalizuje nieudany zapis, który API powinno przedstawić jako HTTP 503."""


class PredictionRepository(ABC):
    """Określa minimalny kontrakt persistence niezależny od bazy danych."""

    @abstractmethod
    def save_prediction(self, record: PredictionRecord) -> None:
        """Zapisuje rekord lub zgłasza PersistenceError; w sql zatwierdza transakcję."""
        raise NotImplementedError

    def close(self) -> None:
        """Zwalnia zasoby repository, jeśli takie istnieją."""
        return None


class DisabledPredictionRepository(PredictionRepository):
    """Obsługuje jawny brak zapisu bez plików, połączeń ani danych w pamięci."""

    def save_prediction(self, record: PredictionRecord) -> None:
        """Pomija zapis i nie zwraca identyfikatora rekordu."""
        return None


def create_repository(
    settings: ApiSettings,
    *,
    override: PredictionRepository | None = None,
) -> PredictionRepository:
    """Wybiera obsługiwany tryb, pozwalając podstawić repository w testach."""
    if override is not None:
        return override
    if settings.persistence_mode == "disabled":
        return DisabledPredictionRepository()
    from asi_project.api.sql_repository import SqlPredictionRepository

    if settings.database_url is None:
        raise ValueError("DATABASE_URL is required when PERSISTENCE_MODE=sql.")
    return SqlPredictionRepository(settings.database_url.get_secret_value())
