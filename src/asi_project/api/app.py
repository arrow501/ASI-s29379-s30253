"""Aplikacja FastAPI z jednorazowym wczytaniem modelu, healthcheckiem i predykcją."""

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from asi_project.api.repository import (
    PersistenceError,
    PredictionRecord,
    PredictionRepository,
    create_repository,
)
from asi_project.api.schemas import HealthResponse, PredictionRequest, PredictionResponse
from asi_project.api.settings import ApiSettings
from asi_project.model_package import load_model_package, predict_model_package

_VERSION_REF = re.compile(r"[^/:\s]+/[^/:\s]+/[^/:\s]+:v[0-9]+")


def _read_model_receipt(package_dir: Path) -> dict:
    """Wczytuje potwierdzenie S3 zawierające konkretną wersję artefaktu."""
    receipt_path = package_dir.parent / f"{package_dir.name}.wandb.json"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("Cannot read valid model artifact receipt.") from error

    if not isinstance(receipt, dict):
        raise ValueError("Model artifact receipt must be an object.")

    artifact_ref = receipt.get("artifact_ref")
    if not isinstance(artifact_ref, str) or not _VERSION_REF.fullmatch(artifact_ref):
        raise ValueError("artifact_ref must identify entity/project/artifact:vN.")

    return receipt


def create_app(
    model_package_path: str | Path | None = None,
    *,
    persistence_mode: str | None = None,
    settings: ApiSettings | None = None,
    repository: PredictionRepository | None = None,
) -> FastAPI:
    """Tworzy aplikację; kosztowne wczytywanie wykonuje dopiero podczas startu."""

    if settings is not None and (model_package_path is not None or persistence_mode is not None):
        raise ValueError("Pass either settings or individual configuration overrides, not both.")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Wczytuje model raz na cykl życia aplikacji i udostępnia go endpointom."""
        if settings is None:
            overrides = {}
            if model_package_path is not None:
                overrides["MODEL_PACKAGE_PATH"] = model_package_path
            if persistence_mode is not None:
                overrides["PERSISTENCE_MODE"] = persistence_mode
            configuration = ApiSettings(**overrides)
        else:
            configuration = settings

        package_dir = configuration.model_package_path
        receipt = _read_model_receipt(package_dir)
        model, metadata = load_model_package(package_dir)

        for name in ("git_sha", "data_fingerprint"):
            if receipt.get(name) != metadata[name]:
                raise ValueError(f"Model receipt {name} does not match package metadata.")

        active_repository = create_repository(configuration, override=repository)
        try:
            application.state.settings = configuration
            application.state.repository = active_repository
            application.state.model = model
            application.state.model_metadata = metadata
            application.state.model_version = receipt["artifact_ref"]
            application.state.persistence = configuration.persistence_mode
            yield
        finally:
            try:
                if repository is None:
                    active_repository.close()
            finally:
                application.state.repository = None
                application.state.settings = None
                application.state.model = None
                application.state.model_metadata = None
                application.state.model_version = None
                application.state.persistence = None

    application = FastAPI(title="Bank Marketing API", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        # Błędne wejście może zawierać NaN lub Infinity, których JSON nie obsługuje.
        details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @application.get("/healthz", response_model=HealthResponse)
    def healthz(request: Request) -> HealthResponse:
        """Zwraca wersję wczytanego modelu i tryb persistence bez predykcji."""
        return HealthResponse(
            status="ok",
            model_version=request.app.state.model_version,
            persistence=request.app.state.persistence,
        )

    @application.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
        """Przewiduje jeden rekord przez wspólną obsługę pakietu i zapisany próg."""
        raw_data = pd.DataFrame([payload.model_dump()])
        try:
            result = predict_model_package(
                request.app.state.model,
                request.app.state.model_metadata,
                raw_data,
            )
            if (
                not isinstance(result, pd.DataFrame)
                or result.shape != (1, 2)
                or set(result.columns) != {"prediction", "probability_positive"}
                or not result.index.equals(raw_data.index)
            ):
                raise ValueError("Prediction must return one matching row and two result columns.")

            row = result.iloc[0]
            response = PredictionResponse(
                prediction=row["prediction"],
                probability_positive=row["probability_positive"],
                model_version=request.app.state.model_version,
            )
        except Exception as error:
            # Klient dostaje stały komunikat, a przyczyna pozostaje w łańcuchu wyjątków.
            raise HTTPException(status_code=500, detail="Prediction failed.") from error

        record = PredictionRecord(
            input_payload=payload.model_dump(),
            prediction=response.prediction,
            probability_positive=response.probability_positive,
            model_version=response.model_version,
        )
        try:
            request.app.state.repository.save_prediction(record)
        except PersistenceError as error:
            raise HTTPException(status_code=503, detail="Prediction persistence failed.") from error

        return response

    return application


# Import modułu nie wczytuje modelu; robi to dopiero lifespan serwera.
app = create_app()
