"""Transakcyjny zapis predykcji w SQLAlchemy."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import JSON, DateTime, Float, String, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError, SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from asi_project.api.repository import PersistenceError, PredictionRecord, PredictionRepository


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    """Czas zapisu w UTC (SQLite przechowuje go bez informacji o strefie)."""

    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    input_payload: Mapped[dict[str, object]] = mapped_column(JSON)
    prediction: Mapped[str] = mapped_column(String(3))
    probability_positive: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String)


class SqlPredictionRepository(PredictionRepository):
    """Utrzymuje engine i otwiera osobną sesję dla każdego zapisu."""

    def __init__(self, database_url: str):
        try:
            url = make_url(database_url)
        except (ArgumentError, ValueError):
            raise ValueError("Invalid DATABASE_URL.") from None
        if (
            url.drivername not in {"sqlite", "sqlite+pysqlite"}
            or not url.database
            or url.database == ":memory:"
            or url.query
        ):
            raise ValueError("DATABASE_URL must point to a SQLite file.")
        try:
            # SQLite ma jednego writera; kolejkuj zapisy wewnątrz instancji API.
            self._engine = create_engine(url, pool_size=1, max_overflow=0)
            try:
                Base.metadata.create_all(self._engine)
            except BaseException:
                self._engine.dispose()
                raise
        except (SQLAlchemyError, ValueError, TypeError):
            raise PersistenceError("Database initialization failed.") from None
        self._sessions = sessionmaker(self._engine)

    def save_prediction(self, record: PredictionRecord) -> None:
        """Zatwierdza pełny rekord; context manager wycofuje nieudaną transakcję."""
        try:
            with self._sessions.begin() as session:
                session.add(
                    Prediction(
                        id=record.request_id or str(uuid4()),
                        created_at=datetime.now(UTC),
                        input_payload=record.input_payload,
                        prediction=record.prediction,
                        probability_positive=record.probability_positive,
                        model_version=record.model_version,
                    )
                )
        except SQLAlchemyError:
            raise PersistenceError("Prediction persistence failed.") from None

    def close(self) -> None:
        """Zwalnia połączenia należące do repository."""
        self._engine.dispose()
