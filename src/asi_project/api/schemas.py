"""Schematy żądań i odpowiedzi API zgodne z kontraktem Bank Marketing."""

from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from asi_project.data import normalize_input

# Kategorie wariantu bank-full; nie zależą od kategorii obecnych w danym treningu.
CATEGORICAL_VALUES: dict[str, frozenset[str]] = {
    "job": frozenset(
        {
            "admin.",
            "blue-collar",
            "entrepreneur",
            "housemaid",
            "management",
            "retired",
            "self-employed",
            "services",
            "student",
            "technician",
            "unemployed",
            "unknown",
        }
    ),
    "marital": frozenset({"divorced", "married", "single"}),
    "education": frozenset({"primary", "secondary", "tertiary", "unknown"}),
    "default": frozenset({"yes", "no"}),
    "housing": frozenset({"yes", "no"}),
    "loan": frozenset({"yes", "no"}),
    "contact": frozenset({"cellular", "telephone", "unknown"}),
    "month": frozenset(
        {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"}
    ),
    "poutcome": frozenset({"failure", "other", "success", "unknown"}),
}


class _ApiSchema(BaseModel):
    """Wymaga poprawnych typów, znanych pól i skończonych wartości liczbowych."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class PredictionRequest(_ApiSchema):
    """Waliduje jeden rekord, zachowując wejście sprzed normalizacji."""

    age: Annotated[int, Field(gt=0, le=2**63 - 1)] | None
    balance: float | None
    day: Annotated[int, Field(ge=1, le=31)] | None
    campaign: Annotated[int, Field(ge=1, le=2**63 - 1)] | None
    pdays: Annotated[int, Field(ge=-1, le=2**63 - 1)] | None
    previous: Annotated[int, Field(ge=0, le=2**63 - 1)] | None
    job: str | None
    marital: str | None
    education: str | None
    default: str | None
    housing: str | None
    loan: str | None
    contact: str | None
    month: str | None
    poutcome: str | None

    @model_validator(mode="after")
    def validate_categories(self) -> Self:
        """Sprawdza kategorie na wspólnie znormalizowanej kopii danych."""
        normalized = normalize_input(pd.DataFrame([self.model_dump()]))
        for name, allowed in CATEGORICAL_VALUES.items():
            value = normalized.at[0, name]
            if pd.notna(value) and value not in allowed:
                raise ValueError(f"{name}: expected one of {', '.join(sorted(allowed))}")
        return self


class PredictionResponse(_ApiSchema):
    """Opisuje etykietę, prawdopodobieństwo klasy yes i wersję modelu."""

    prediction: Literal["yes", "no"]
    probability_positive: Annotated[float, Field(ge=0, le=1)]
    model_version: Annotated[str, Field(min_length=1)]

    @field_validator("model_version")
    @classmethod
    def validate_model_version(cls, value: str) -> str:
        """Odrzuca wersję składającą się wyłącznie z białych znaków."""
        if not value.strip():
            raise ValueError("model_version must not be blank")
        return value


class HealthResponse(_ApiSchema):
    """Opisuje status uruchomionej aplikacji i aktywny tryb persistence."""

    status: Literal["ok"]
    model_version: Annotated[str, Field(min_length=1)]
    persistence: Literal["disabled", "sql"]

    @field_validator("model_version")
    @classmethod
    def validate_model_version(cls, value: str) -> str:
        """Odrzuca wersję składającą się wyłącznie z białych znaków."""
        if not value.strip():
            raise ValueError("model_version must not be blank")
        return value
