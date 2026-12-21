"""Kontrakt repository, brak I/O w disabled i przekazanie predykcji do zapisu."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import asi_project.api.app as api_module
from asi_project.api.app import create_app
from asi_project.api.repository import (
    DisabledPredictionRepository,
    PersistenceError,
    PredictionRecord,
    PredictionRepository,
    create_repository,
)
from asi_project.api.settings import ApiSettings
from asi_project.api.sql_repository import SqlPredictionRepository

ARTIFACT_REF = "test-team/test-project/bank-marketing-model:v7"


class RecordingRepository(PredictionRepository):
    """Testowe repository ujawniające wywołania, bez bazy i plików."""

    def __init__(self):
        self.records = []
        self.calls = 0
        self.failure = None

    def save_prediction(self, record: PredictionRecord) -> None:
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        self.records.append(record)


@pytest.fixture
def request_data():
    """Zwraca jeden kompletny rekord Bank Marketing."""
    return {
        "age": 35,
        "balance": 1200,
        "day": 12,
        "campaign": 1,
        "pdays": -1,
        "previous": 0,
        "job": "technician",
        "marital": "married",
        "education": "secondary",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "poutcome": "unknown",
    }


@pytest.fixture
def api_bundle(make_api_package, monkeypatch):
    """Podstawia model i predykcję, aby badać wyłącznie granicę HTTP/persistence."""
    package_dir, _, metadata = make_api_package(ARTIFACT_REF)
    loader = Mock(return_value=(object(), metadata))
    predictor = Mock(
        return_value=pd.DataFrame({"prediction": ["yes"], "probability_positive": [0.18]})
    )
    monkeypatch.setattr(api_module, "load_model_package", loader)
    monkeypatch.setattr(api_module, "predict_model_package", predictor)
    return package_dir, loader, predictor


def test_disabled_repository_does_not_create_files_or_open_sqlite(
    tmp_path, monkeypatch, request_data
):
    connection = Mock(side_effect=AssertionError("disabled must not connect to SQLite"))
    monkeypatch.setattr(sqlite3, "connect", connection)
    monkeypatch.setattr(sqlite3.dbapi2, "connect", connection)
    settings = ApiSettings(
        MODEL_PACKAGE_PATH=tmp_path / "package",
        DATABASE_URL=f"sqlite:///{(tmp_path / 'predictions.sqlite').as_posix()}",
    )
    repository = create_repository(settings)
    record = PredictionRecord(request_data, "yes", 0.18, ARTIFACT_REF)
    assert isinstance(repository, DisabledPredictionRepository)
    assert repository.save_prediction(record) is None
    assert list(tmp_path.iterdir()) == []
    connection.assert_not_called()


def test_repository_override_is_preserved_in_disabled():
    settings = ApiSettings(MODEL_PACKAGE_PATH="package")
    repository = RecordingRepository()
    assert create_repository(settings, override=repository) is repository


def test_sql_factory_creates_repository(tmp_path):
    settings = sql_settings(tmp_path / "package", tmp_path / "predictions.sqlite")
    repository = create_repository(settings)
    try:
        assert isinstance(repository, SqlPredictionRepository)
        assert (tmp_path / "predictions.sqlite").is_file()
    finally:
        repository.close()


def test_default_repository_is_created_once_and_cleared_on_shutdown(api_bundle, request_data):
    package_dir, loader, _ = api_bundle
    application = create_app(package_dir, persistence_mode="disabled")
    with TestClient(application) as client:
        repository = application.state.repository
        assert isinstance(repository, DisabledPredictionRepository)
        for _ in range(2):
            assert (
                client.post(
                    "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
                ).status_code
                == 200
            )
            assert application.state.repository is repository
    loader.assert_called_once()
    assert application.state.repository is None


def test_separate_applications_have_separate_default_repositories(api_bundle):
    package_dir, _, _ = api_bundle
    first = create_app(package_dir, persistence_mode="disabled")
    second = create_app(package_dir, persistence_mode="disabled")
    with TestClient(first), TestClient(second):
        assert first.state.repository is not second.state.repository


def test_predict_passes_complete_record_with_input_before_normalization(api_bundle, request_data):
    package_dir, _, _ = api_bundle
    request_data.update({"job": " technician ", "education": "   ", "pdays": -1})
    repository = RecordingRepository()
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 200
    assert repository.calls == 1 and len(repository.records) == 1
    record = repository.records[0]
    assert isinstance(record, PredictionRecord)
    assert record.input_payload == request_data
    assert record.input_payload["job"] == " technician "
    assert record.input_payload["education"] == "   "
    assert record.input_payload["pdays"] == -1
    assert record.prediction == response.json()["prediction"]
    assert record.probability_positive == response.json()["probability_positive"]
    assert record.model_version == response.json()["model_version"] == ARTIFACT_REF
    json.dumps(record.input_payload, allow_nan=False)


def test_explicit_nulls_remain_null_in_record(api_bundle, request_data):
    package_dir, _, _ = api_bundle
    request_data["pdays"] = None
    repository = RecordingRepository()
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code
            == 200
        )
    assert repository.records[0].input_payload["pdays"] is None


def test_each_successful_request_has_its_own_record(api_bundle, request_data):
    package_dir, _, _ = api_bundle
    repository = RecordingRepository()
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code
            == 200
        )
        request_data["age"] = 60
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code
            == 200
        )
    assert repository.calls == 2
    assert repository.records[0].input_payload["age"] == 35
    assert repository.records[1].input_payload["age"] == 60
    assert repository.records[0] is not repository.records[1]


def test_save_runs_after_prediction_before_success_response(api_bundle, request_data):
    package_dir, _, predictor = api_bundle
    events = []
    result = predictor.return_value

    def predict(*args):
        events.append("predict")
        return result

    predictor.side_effect = predict
    repository = Mock(spec=PredictionRepository)
    repository.save_prediction.side_effect = lambda record: events.append("save")
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 200
    assert events == ["predict", "save"]


def test_healthcheck_does_not_write_or_predict(api_bundle):
    package_dir, _, predictor = api_bundle
    repository = RecordingRepository()
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        assert client.get("/healthz").status_code == 200
    assert repository.calls == 0
    predictor.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [{"age": "35"}, {"month": "banan"}, {"y": "yes"}, {"duration": 100}],
)
def test_invalid_input_does_not_predict_or_save(api_bundle, request_data, change):
    package_dir, _, predictor = api_bundle
    request_data.update(change)
    repository = RecordingRepository()
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 422
    assert repository.calls == 0
    predictor.assert_not_called()


def test_prediction_failure_does_not_save(api_bundle, request_data):
    package_dir, _, predictor = api_bundle
    predictor.side_effect = RuntimeError("Private model failure.")
    repository = RecordingRepository()
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 500
    assert repository.calls == 0


@pytest.mark.parametrize("failure", ["empty", "invalid_probability", "invalid_label"])
def test_invalid_prediction_result_does_not_save(api_bundle, request_data, failure):
    package_dir, _, predictor = api_bundle
    frame = predictor.return_value.copy()
    if failure == "empty":
        frame = frame.iloc[:0]
    elif failure == "invalid_probability":
        frame.loc[0, "probability_positive"] = float("nan")
    else:
        frame.loc[0, "prediction"] = "invalid"
    predictor.return_value = frame
    repository = RecordingRepository()
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 500
    assert repository.calls == 0


def test_persistence_error_returns_503_without_retry_or_fallback(api_bundle, request_data):
    package_dir, _, predictor = api_bundle
    repository = RecordingRepository()
    repository.failure = PersistenceError("Private database failure.")
    application = create_app(package_dir, persistence_mode="disabled", repository=repository)
    with TestClient(application) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
        assert application.state.repository is repository
        assert client.get("/healthz").status_code == 200
    assert response.status_code == 503
    assert response.json() == {"detail": "Prediction persistence failed."}
    assert "Private database" not in response.text
    assert repository.calls == 1
    assert repository.records == []
    predictor.assert_called_once()


def test_repository_can_be_used_after_a_reported_save_failure(api_bundle, request_data):
    package_dir, _, _ = api_bundle
    repository = RecordingRepository()
    repository.failure = PersistenceError("Temporary failure.")
    with TestClient(
        create_app(package_dir, persistence_mode="disabled", repository=repository)
    ) as client:
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code
            == 503
        )
        repository.failure = None
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code
            == 200
        )
    assert repository.calls == 2
    assert len(repository.records) == 1


def test_unexpected_repository_bug_is_not_reported_as_success(api_bundle, request_data, capsys):
    package_dir, _, _ = api_bundle
    repository = RecordingRepository()
    repository.failure = RuntimeError("Private programming error.")
    application = create_app(package_dir, persistence_mode="disabled", repository=repository)
    with TestClient(application, raise_server_exceptions=False) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 500
    assert "Private programming" not in response.text
    assert repository.calls == 1
    output = capsys.readouterr().out
    event = json.loads(output)
    assert (event["http_status"], event["status"]) == (500, "persistence_failed")
    assert "Private programming" not in output


def sql_settings(package, database):
    return ApiSettings(
        MODEL_PACKAGE_PATH=package,
        PERSISTENCE_MODE="sql",
        DATABASE_URL=f"sqlite:///{database.as_posix()}",
    )


def rows(database):
    with closing(sqlite3.connect(database)) as connection:
        return connection.execute(
            "SELECT id, created_at, input_payload, prediction, probability_positive, model_version FROM predictions"
        ).fetchall()


def test_sql_override_is_caller_owned(api_bundle, tmp_path, request_data):
    package, _, _ = api_bundle
    database = tmp_path / "predictions.sqlite"
    repository = Mock(spec=PredictionRepository)
    with TestClient(
        create_app(settings=sql_settings(package, database), repository=repository)
    ) as client:
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code
            == 200
        )
    repository.save_prediction.assert_called_once()
    repository.close.assert_not_called()
    assert not database.exists()


def test_sql_http_write_and_recovery(api_bundle, tmp_path, request_data):
    package, _, predictor = api_bundle
    database = tmp_path / "predictions.sqlite"
    application = create_app(settings=sql_settings(package, database))
    request_data.update(job=" technician ", pdays=-1, balance=-20, education=None)
    with TestClient(application) as client:
        assert client.get("/healthz").json()["persistence"] == "sql"
        assert rows(database) == []
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=dict(request_data, age="35")
            ).status_code
            == 422
        )
        assert rows(database) == []
        predictor.side_effect = RuntimeError("Private model failure")
        assert (
            client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code
            == 500
        )
        assert rows(database) == []
        predictor.side_effect = None
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "CREATE TRIGGER reject_prediction BEFORE INSERT ON predictions BEGIN SELECT RAISE(ABORT, 'private failure'); END"
            )
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
        assert response.status_code == 503
        assert response.json() == {"detail": "Prediction persistence failed."}
        assert rows(database) == []
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("DROP TRIGGER reject_prediction")
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
        assert response.status_code == 200
        assert response.json() == {
            "prediction": "yes",
            "probability_positive": 0.18,
            "model_version": ARTIFACT_REF,
        }
        [row] = rows(database)
        assert row[0] and row[1]
        assert json.loads(row[2]) == request_data
        assert row[3:] == ("yes", 0.18, ARTIFACT_REF)
    assert application.state.repository is None
    assert rows(database) == [row]


def test_invalid_model_does_not_create_database(api_bundle, tmp_path):
    package, loader, _ = api_bundle
    loader.side_effect = ValueError("Invalid model")
    database = tmp_path / "predictions.sqlite"
    with (
        pytest.raises(ValueError, match="Invalid model"),
        TestClient(create_app(settings=sql_settings(package, database))),
    ):
        pytest.fail("Invalid model must prevent startup")
    assert not database.exists()


def test_sql_lifespan_closes_owned_engines(api_bundle, tmp_path, monkeypatch):
    package, _, _ = api_bundle
    first = create_app(settings=sql_settings(package, tmp_path / "first.sqlite"))
    second = create_app(settings=sql_settings(package, tmp_path / "second.sqlite"))
    close = Mock(side_effect=SqlPredictionRepository.close)
    monkeypatch.setattr(SqlPredictionRepository, "close", lambda self: close(self))
    with TestClient(first), TestClient(second):
        one, two = first.state.repository, second.state.repository
        assert one._engine is not two._engine
    assert close.call_args_list == [((two,), {}), ((one,), {})]
    assert first.state.repository is second.state.repository is None


def test_sql_invalid_database_prevents_startup(api_bundle, tmp_path):
    package, _, _ = api_bundle
    with (
        pytest.raises(PersistenceError, match="Database initialization failed"),
        TestClient(create_app(settings=sql_settings(package, tmp_path / "missing" / "db.sqlite"))),
    ):
        pytest.fail("Database must be available")


@pytest.mark.parametrize("mode", ["sql", "disabled"])
@pytest.mark.parametrize("key", [None, "wrong", "test-api-key"])
@pytest.mark.parametrize("body", ["valid", "invalid", "malformed"])
def test_authentication_matrix(api_bundle, tmp_path, request_data, mode, key, body):
    package, _, predictor = api_bundle
    database = tmp_path / "auth.sqlite"
    settings = ApiSettings(
        MODEL_PACKAGE_PATH=package,
        PERSISTENCE_MODE=mode,
        DATABASE_URL=f"sqlite:///{database.as_posix()}",
    )
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["X-API-Key"] = key
    payload = (
        "{invalid"
        if body == "malformed"
        else json.dumps(dict(request_data, age="bad") if body == "invalid" else request_data)
    )
    expected = 401 if key != "test-api-key" else 200 if body == "valid" else 422
    with TestClient(create_app(settings=settings)) as client:
        assert client.get("/healthz").status_code == 200
        response = client.post("/predict", headers=headers, content=payload)
        assert response.status_code == expected
        assert predictor.call_count == int(expected == 200)
        if mode == "sql":
            assert len(rows(database)) == int(expected == 200)
        else:
            assert not database.exists()


def test_duplicate_and_non_ascii_header_rejected(api_bundle, request_data):
    package, _, predictor = api_bundle
    with TestClient(create_app(package)) as client:
        for headers in [
            [("X-API-Key", "test-api-key"), ("X-API-Key", "test-api-key")],
            [(b"X-API-Key", b"\xff")],
        ]:
            assert client.post("/predict", headers=headers, json=request_data).status_code == 401
    predictor.assert_not_called()


def test_openapi_declares_key_security():
    schema = create_app().openapi()
    assert schema["components"]["securitySchemes"]["APIKeyHeader"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-API-Key",
    }
    assert schema["paths"]["/predict"]["post"]["security"] == [{"APIKeyHeader": []}]
    assert "security" not in schema["paths"]["/healthz"]["get"]
    assert {"200", "400", "401", "422", "500", "503"} <= set(
        schema["paths"]["/predict"]["post"]["responses"]
    )


def test_invalid_utf8_body_requires_auth_and_never_predicts(api_bundle):
    package, _, predictor = api_bundle
    body = b'{"job":"\xff"}'
    with TestClient(create_app(package)) as client:
        headers = {"Content-Type": "application/json"}
        assert client.post("/predict", content=body, headers=headers).status_code == 401
        headers["X-API-Key"] = "test-api-key"
        response = client.post("/predict", content=body, headers=headers)
        assert response.status_code == 400
        assert isinstance(response.json()["detail"], str)
    predictor.assert_not_called()


@pytest.mark.parametrize("mode", ["sql", "disabled"])
def test_prediction_logs_http_outcomes(
    api_bundle, tmp_path, request_data, capsys, mode, monkeypatch
):
    from datetime import UTC, datetime
    from uuid import UUID

    package, _, predictor = api_bundle
    database = tmp_path / "private-database-canary.sqlite"
    settings = ApiSettings(
        MODEL_PACKAGE_PATH=package,
        PERSISTENCE_MODE=mode,
        DATABASE_URL=f"sqlite:///{database.as_posix()}",
        API_KEY="private-token-canary",
    )
    headers = {"X-API-Key": "private-token-canary"}
    emit = api_module.log_prediction

    def verify_committed_before_log(logger, **event):
        if mode == "sql" and event["http_status"] == 200:
            assert len(rows(database)) == 1
            with closing(sqlite3.connect(database)) as connection:
                assert connection.execute("SELECT id FROM predictions").fetchone() == (
                    event["request_id"],
                )
        emit(logger, **event)

    monkeypatch.setattr(api_module, "log_prediction", verify_committed_before_log)
    application = create_app(settings=settings)
    with TestClient(application) as client:
        assert client.get("/healthz").status_code == 200
        assert client.post("/predict", json=request_data).status_code == 401
        assert (
            client.post("/predict", headers=headers, json=dict(request_data, age="bad")).status_code
            == 422
        )
        assert capsys.readouterr().out == ""
        predictor.side_effect = RuntimeError("private-exception-canary")
        assert client.post("/predict", headers=headers, json=request_data).status_code == 500
        predictor.side_effect = None
        if mode == "sql":
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute(
                    "CREATE TRIGGER reject_prediction BEFORE INSERT ON predictions BEGIN SELECT RAISE(ABORT, 'private-exception-canary'); END"
                )
            assert client.post("/predict", headers=headers, json=request_data).status_code == 503
            assert rows(database) == []
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute("DROP TRIGGER reject_prediction")
        assert client.post("/predict", headers=headers, json=request_data).status_code == 200
        if mode == "sql":
            assert len(rows(database)) == 1
    output = capsys.readouterr().out
    events = [json.loads(line) for line in output.splitlines()]
    expected = [(500, "prediction_failed")]
    if mode == "sql":
        expected.append((503, "persistence_failed"))
    expected.append((200, "success"))
    assert [(event["http_status"], event["status"]) for event in events] == expected
    assert len({event["request_id"] for event in events}) == len(events)
    for event in events:
        assert UUID(event["request_id"]).version == 4
        assert datetime.fromisoformat(event["timestamp"]).tzinfo == UTC
        assert event["duration_ms"] >= 0
        assert event["model_version"] == ARTIFACT_REF
        assert event["persistence"] == mode
        assert event["event"] == "prediction"
        assert event["severity"] == ("INFO" if event["http_status"] == 200 else "ERROR")
        assert ("prediction" in event) == (event["http_status"] == 200)
        assert ("probability_positive" in event) == (event["http_status"] == 200)
        assert "input_payload" not in event
    assert events[-1]["prediction"] == "yes"
    assert events[-1]["probability_positive"] == 0.18
    assert "private-" not in output


def test_concurrent_prediction_logs_are_complete(api_bundle, request_data, capsys):
    from concurrent.futures import ThreadPoolExecutor

    package, _, _ = api_bundle
    with TestClient(create_app(package)) as first, TestClient(create_app(package)) as second:

        def predict(client):
            return client.post(
                "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
            ).status_code

        with ThreadPoolExecutor(max_workers=4) as executor:
            assert list(executor.map(predict, [first, second] * 8)) == [200] * 16
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(events) == len({event["request_id"] for event in events}) == 16
    assert all(event["status"] == "success" for event in events)
