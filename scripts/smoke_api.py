"""Sprawdza kontrakt HTTP uruchomionego API, autoryzację i persistence."""

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import httpx
from dotenv import dotenv_values

from asi_project.api.schemas import HealthResponse, PredictionResponse
from asi_project.api.settings import validate_api_key
from asi_project.model_artifacts import validate_artifact_ref

SMOKE_PAYLOAD = {
    "age": 43,
    "balance": 4321,
    "day": 12,
    "campaign": 2,
    "pdays": -1,
    "previous": 0,
    "job": "technician",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "poutcome": "unknown",
}

SQLITE_SNAPSHOT_SCRIPT = """
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

database = Path(sys.argv[1]).resolve().as_uri() + "?mode=ro"
with closing(sqlite3.connect(database, uri=True)) as connection:
    connection.row_factory = sqlite3.Row
    records = connection.execute(
        "SELECT id, created_at, input_payload, prediction, probability_positive, "
        "model_version FROM predictions"
    ).fetchall()
    result = {}
    for row in records:
        record = dict(row)
        record["input_payload"] = json.loads(record["input_payload"])
        result[record["id"]] = record
    print(json.dumps(result, allow_nan=False))
"""


def read_sqlite_predictions(
    sqlite_path: str, *, container: str | None = None, timeout: float = 10
) -> dict:
    """Odczytuje rekordy SQLite lokalnie lub wewnątrz kontenera, bez zapisu."""
    command = ["docker", "exec", container, "python"] if container else [sys.executable]
    try:
        completed = subprocess.run(
            [*command, "-X", "utf8", "-c", SQLITE_SNAPSHOT_SCRIPT, sqlite_path],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
        return json.loads(completed.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ValueError("Cannot read predictions from SQLite. Check path and container.") from None


def verify_saved_prediction(before: dict, after: dict, prediction: PredictionResponse) -> str:
    """Potwierdza jeden nowy rekord oraz zgodność zapisanego wejścia i wyniku."""
    new_ids = after.keys() - before.keys()
    if len(new_ids) != 1 or any(after.get(key) != row for key, row in before.items()):
        raise ValueError("Expected exactly one new prediction and unchanged existing records.")

    record_id = next(iter(new_ids))
    record = after[record_id]
    if record["input_payload"] != SMOKE_PAYLOAD:
        raise ValueError("Saved prediction input differs from the HTTP request.")
    if any(record[field] != value for field, value in prediction.model_dump().items()):
        raise ValueError("Saved prediction differs from the HTTP response.")
    return record_id


def read_api_key(env_file: Path) -> str:
    """Odczytuje klucz bez wypisywania jego wartości."""
    keys = [value for name, value in os.environ.items() if name.lower() == "api_key"]
    if not keys:
        keys = [
            value
            for name, value in dotenv_values(env_file, interpolate=False).items()
            if name.lower() == "api_key"
        ]
    if len(keys) > 1:
        raise ValueError("Use a single API_KEY entry.")
    if not keys or keys[0] is None:
        raise ValueError("Set API_KEY in the environment or local .env file.")
    return validate_api_key(keys[0])


def require_status(response: httpx.Response, expected: int, check: str) -> None:
    """Odrzuca nieoczekiwany status bez wypisywania zawartości body."""
    if response.status_code != expected:
        raise ValueError(f"{check}: expected HTTP {expected}, got {response.status_code}.")


def run_smoke(
    client: httpx.Client,
    *,
    api_key: str,
    expected_ref: str,
    persistence: str,
    read_predictions: Callable[[], dict] | None = None,
) -> dict:
    """Sprawdza healthcheck, predykcję i odrzucanie niepoprawnych żądań."""
    from pydantic import ValidationError

    validate_api_key(api_key)
    validate_artifact_ref(expected_ref)
    if persistence == "sql" and read_predictions is None:
        raise ValueError("SQL persistence requires a database reader.")
    reader = read_predictions if persistence == "sql" else None
    response = client.get("/healthz")
    require_status(response, 200, "Healthcheck")
    try:
        health = HealthResponse.model_validate_json(response.content)
    except ValidationError:
        raise ValueError("Invalid /healthz response schema.") from None
    if health.persistence != persistence:
        raise ValueError("Unexpected persistence mode.")
    if health.model_version != expected_ref:
        raise ValueError("Unexpected model version in /healthz.")

    before = reader() if reader else {}
    headers = {"X-API-Key": api_key}
    response = client.post("/predict", headers=headers, json=SMOKE_PAYLOAD)
    require_status(response, 200, "Authorized prediction")
    try:
        prediction = PredictionResponse.model_validate_json(response.content)
    except ValidationError:
        raise ValueError("Invalid /predict response schema.") from None
    if prediction.model_version != expected_ref:
        raise ValueError("Unexpected model version in /predict.")

    database_result = {"database_check": "not_required"}
    if reader:
        after = reader()
        record_id = verify_saved_prediction(before, after, prediction)
        database_result = {
            "database_check": "passed",
            "records_before": len(before),
            "records_after": len(after),
            "prediction_id": record_id,
        }

    require_status(client.post("/predict", json=SMOKE_PAYLOAD), 401, "Missing API key")
    wrong_key = "invalid-smoke-key" if api_key != "invalid-smoke-key" else "other-invalid-key"
    response = client.post("/predict", headers={"X-API-Key": wrong_key}, json=SMOKE_PAYLOAD)
    require_status(response, 401, "Incorrect API key")
    response = client.post("/predict", headers=headers, json={**SMOKE_PAYLOAD, "age": -1})
    require_status(response, 422, "Invalid input")

    if reader and reader() != after:
        raise ValueError("Rejected requests changed the prediction records.")

    return {
        "http_checks": "passed",
        "health": health.model_dump(),
        "prediction": prediction.model_dump(),
        "missing_api_key": 401,
        "incorrect_api_key": 401,
        "invalid_input": 422,
        **database_result,
    }


def main(argv=None) -> int:
    """Uruchamia smoke test z parametrami dostosowanymi do środowiska."""
    parser = argparse.ArgumentParser(description="Check the HTTP contract of a running API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--persistence", choices=["sql", "disabled"], default="sql")
    parser.add_argument("--expected-ref", required=True, help="Expected concrete W&B artifact ref")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--sqlite-path", help="SQLite file path (inside container if specified)")
    parser.add_argument("--container", help="Docker container hosting the SQLite file")
    parser.add_argument("--timeout", type=float, default=10, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number.")
    if args.persistence == "sql" and not args.sqlite_path:
        parser.error("--sqlite-path is required for SQL persistence.")

    read_predictions = None
    if args.persistence == "sql":
        read_predictions = partial(
            read_sqlite_predictions,
            args.sqlite_path,
            container=args.container,
            timeout=args.timeout,
        )

    try:
        api_key = read_api_key(args.env_file)
        with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
            result = run_smoke(
                client,
                api_key=api_key,
                expected_ref=args.expected_ref,
                persistence=args.persistence,
                read_predictions=read_predictions,
            )
    except (httpx.RequestError, httpx.InvalidURL) as error:
        print(f"API smoke failed: HTTP request failed ({type(error).__name__}).", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"API smoke failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
