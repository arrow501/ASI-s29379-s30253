"""Jednowierszowe zdarzenia predykcji na stdout."""

import json
import logging
import sys
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from asi_project.api.schemas import PredictionResponse


def create_prediction_logger() -> logging.Logger:
    logger = logging.Logger("asi_project.api.predictions", level=logging.INFO)
    logger.propagate = False
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def log_prediction(
    logger: logging.Logger,
    *,
    started: float,
    model_version: str,
    persistence: str,
    status: str,
    http_status: int,
    response: PredictionResponse | None,
) -> None:
    success = http_status == 200
    event = {
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "severity": "INFO" if success else "ERROR",
        "event": "prediction",
        "request_id": str(uuid4()),
        "model_version": model_version,
        "persistence": persistence,
        "status": status,
        "http_status": http_status,
        "duration_ms": round((perf_counter() - started) * 1000, 3),
    }
    if success and response is not None:
        event.update(
            prediction=response.prediction, probability_positive=response.probability_positive
        )
    logger.log(
        logging.INFO if success else logging.ERROR,
        json.dumps(event, allow_nan=False, separators=(",", ":")),
    )
