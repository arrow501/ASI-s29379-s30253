"""Weryfikacja wspólnego smoke testu HTTP i persistence bez zewnętrznych usług."""

import importlib.util
import json
import sqlite3
import subprocess
from contextlib import closing
from functools import partial
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from asi_project.api.app import create_app
from asi_project.api.settings import ApiSettings
from asi_project.provenance import artifact_inventory

ARTIFACT_REF = "team/project/model:v7"
API_KEY = "test-smoke-key"
HEALTH = {"status": "ok", "persistence": "disabled", "model_version": ARTIFACT_REF}
PREDICTION = {
    "prediction": "yes",
    "probability_positive": 0.18,
    "model_version": ARTIFACT_REF,
}


@pytest.fixture
def command(repo_root):
    spec = importlib.util.spec_from_file_location(
        "smoke_api_command", repo_root / "scripts/smoke_api.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def responses():
    return [
        httpx.Response(200, json=HEALTH),
        httpx.Response(200, json=PREDICTION),
        httpx.Response(401),
        httpx.Response(401),
        httpx.Response(422),
    ]


def response_client(responses, requests):
    """Udostępnia odpowiedzi HTTP w kolejności wysyłanych żądań."""
    remaining = iter(responses)

    def handle(request):
        requests.append(request)
        return next(remaining)

    return httpx.Client(base_url="http://smoke.test", transport=httpx.MockTransport(handle))


def test_disabled_checks_http_and_never_reads_database(command, responses):
    requests = []
    reader = Mock(side_effect=AssertionError("Disabled persistence must not read SQLite."))
    with response_client(responses, requests) as client:
        report = command.run_smoke(
            client,
            api_key=API_KEY,
            expected_ref=ARTIFACT_REF,
            persistence="disabled",
            read_predictions=reader,
        )

    assert report["http_checks"] == "passed"
    assert report["database_check"] == "not_required"
    assert report["health"] == HEALTH
    assert report["prediction"] == PREDICTION
    assert [request.url.path for request in requests] == ["/healthz", *["/predict"] * 4]
    assert [request.method for request in requests] == ["GET", *["POST"] * 4]
    assert requests[0].headers.get("X-API-Key") is None
    assert requests[1].headers["X-API-Key"] == API_KEY
    assert requests[2].headers.get("X-API-Key") is None
    assert requests[3].headers["X-API-Key"] != API_KEY
    assert requests[4].headers["X-API-Key"] == API_KEY
    assert all(json.loads(request.content) == command.SMOKE_PAYLOAD for request in requests[1:4])
    assert json.loads(requests[4].content) == {**command.SMOKE_PAYLOAD, "age": -1}
    reader.assert_not_called()


@pytest.mark.parametrize(
    ("index", "field", "value", "message"),
    [
        (0, "status", "error", "healthz response schema"),
        (0, "persistence", "sql", "persistence mode"),
        (0, "model_version", "team/project/model:v8", "model version in /healthz"),
        (0, "unexpected", True, "healthz response schema"),
        (1, "model_version", "team/project/model:v8", "model version in /predict"),
        (1, "prediction", "maybe", "predict response schema"),
        (1, "probability_positive", -0.01, "predict response schema"),
        (1, "probability_positive", 1.01, "predict response schema"),
        (1, "probability_positive", float("nan"), "predict response schema"),
        (1, "probability_positive", float("inf"), "predict response schema"),
        (1, "probability_positive", "0.18", "predict response schema"),
        (1, "probability_positive", True, "predict response schema"),
        (1, "unexpected", True, "predict response schema"),
    ],
)
def test_smoke_rejects_invalid_response(command, responses, index, field, value, message):
    body = {**(HEALTH if index == 0 else PREDICTION), field: value}
    responses[index] = httpx.Response(200, content=json.dumps(body))
    with (
        response_client(responses, []) as client,
        pytest.raises(ValueError, match=message),
    ):
        command.run_smoke(
            client, api_key=API_KEY, expected_ref=ARTIFACT_REF, persistence="disabled"
        )


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("content", ["{}", "not-json"])
def test_smoke_rejects_missing_fields_or_invalid_json(command, responses, index, content):
    responses[index] = httpx.Response(200, content=content)
    with (
        response_client(responses, []) as client,
        pytest.raises(ValueError, match="response schema"),
    ):
        command.run_smoke(
            client, api_key=API_KEY, expected_ref=ARTIFACT_REF, persistence="disabled"
        )


@pytest.mark.parametrize(
    ("index", "status", "message"),
    [
        (0, 503, "Healthcheck"),
        (1, 500, "Authorized prediction"),
        (2, 200, "Missing API key"),
        (3, 200, "Incorrect API key"),
        (4, 200, "Invalid input"),
    ],
)
def test_smoke_rejects_unexpected_http_status(command, responses, index, status, message):
    responses[index] = httpx.Response(status)
    requests = []
    with (
        response_client(responses, requests) as client,
        pytest.raises(ValueError, match=message),
    ):
        command.run_smoke(
            client, api_key=API_KEY, expected_ref=ARTIFACT_REF, persistence="disabled"
        )
    assert len(requests) == index + 1


def test_sql_requires_database_reader(command):
    client = Mock()
    with pytest.raises(ValueError, match="database reader"):
        command.run_smoke(client, api_key=API_KEY, expected_ref=ARTIFACT_REF, persistence="sql")
    client.get.assert_not_called()
    client.post.assert_not_called()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing", "exactly one new prediction"),
        ("duplicate", "exactly one new prediction"),
        ("removed_previous", "unchanged existing records"),
        ("changed_previous", "unchanged existing records"),
        ("input", "input differs"),
        ("label", "differs from the HTTP response"),
        ("probability", "differs from the HTTP response"),
        ("version", "differs from the HTTP response"),
        ("rejected_request_saved", "Rejected requests changed"),
    ],
)
def test_sql_smoke_rejects_incorrect_persistence(command, responses, change, message):
    responses[0] = httpx.Response(200, json={**HEALTH, "persistence": "sql"})
    previous = {"old": {"id": "old", "prediction": "no"}}
    record = {"id": "new", "input_payload": dict(command.SMOKE_PAYLOAD), **PREDICTION}
    after = {**previous, "new": record}
    if change == "missing":
        after = dict(previous)
    elif change == "duplicate":
        after["duplicate"] = {**record, "id": "duplicate"}
    elif change == "removed_previous":
        del after["old"]
    elif change == "changed_previous":
        after["old"] = {**previous["old"], "prediction": "yes"}
    elif change == "input":
        record["input_payload"]["age"] = 99
    elif change == "label":
        record["prediction"] = "no"
    elif change == "probability":
        record["probability_positive"] = 0.21
    elif change == "version":
        record["model_version"] = "team/project/model:v8"

    final = (
        {**after, "extra": {**record, "id": "extra"}}
        if change == "rejected_request_saved"
        else after
    )
    reader = Mock(side_effect=[previous, after, final])
    with (
        response_client(responses, []) as client,
        pytest.raises(ValueError, match=message),
    ):
        command.run_smoke(
            client,
            api_key=API_KEY,
            expected_ref=ARTIFACT_REF,
            persistence="sql",
            read_predictions=reader,
        )


@pytest.mark.parametrize("persistence", ["sql", "disabled"])
def test_smoke_with_real_api_and_sqlite(command, saved_package, tmp_path, persistence):
    package, _ = saved_package
    metadata = json.loads((package / "metadata.json").read_text(encoding="utf-8"))
    receipt = {
        "artifact_ref": ARTIFACT_REF,
        "git_sha": metadata["git_sha"],
        "data_fingerprint": metadata["data_fingerprint"],
        "package_sha256": artifact_inventory(package)["sha256"],
    }
    package.with_suffix(".wandb.json").write_text(json.dumps(receipt), encoding="utf-8")
    database = tmp_path / "smoke database.sqlite"
    settings = ApiSettings(
        MODEL_PACKAGE_PATH=package,
        API_KEY=API_KEY,
        PERSISTENCE_MODE=persistence,
        DATABASE_URL=f"sqlite:///{database.as_posix()}",
        _env_file=None,
    )
    reader = partial(command.read_sqlite_predictions, str(database))
    with TestClient(create_app(settings=settings)) as client:
        reports = [
            command.run_smoke(
                client,
                api_key=API_KEY,
                expected_ref=ARTIFACT_REF,
                persistence=persistence,
                read_predictions=reader,
            )
            for _ in range(2)
        ]

    assert all(report["http_checks"] == "passed" for report in reports)
    if persistence == "disabled":
        assert all(report["database_check"] == "not_required" for report in reports)
        assert not database.exists()
        return

    assert [report["records_before"] for report in reports] == [0, 1]
    assert [report["records_after"] for report in reports] == [1, 2]
    assert all(report["database_check"] == "passed" for report in reports)
    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute(
            "SELECT id, input_payload, prediction, probability_positive, model_version "
            "FROM predictions"
        ).fetchall()
    assert len(rows) == 2
    by_id = {row[0]: row[1:] for row in rows}
    for report in reports:
        stored = by_id[report["prediction_id"]]
        assert json.loads(stored[0]) == command.SMOKE_PAYLOAD
        assert stored[1:] == (
            report["prediction"]["prediction"],
            report["prediction"]["probability_positive"],
            ARTIFACT_REF,
        )


def test_sqlite_reader_does_not_create_missing_database(command, tmp_path):
    database = tmp_path / "missing.sqlite"
    with pytest.raises(ValueError, match="Cannot read predictions from SQLite"):
        command.read_sqlite_predictions(str(database))
    assert not database.exists()


def test_sqlite_reader_uses_container_path_without_host_conversion(command, monkeypatch):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="{}"))
    monkeypatch.setattr(command.subprocess, "run", run)
    path = "/var/lib/asi/predictions.sqlite"
    assert command.read_sqlite_predictions(path, container="api", timeout=5) == {}
    args = run.call_args.args[0]
    assert args[:4] == ["docker", "exec", "api", "python"]
    assert args[-1] == path
    assert run.call_args.kwargs["check"] is True
    assert run.call_args.kwargs["timeout"] == 5


def test_cli_returns_failure_without_leaking_key(command, monkeypatch, capsys):
    monkeypatch.setenv("API_KEY", API_KEY)
    client = httpx.Client(
        base_url="http://smoke.test",
        transport=httpx.MockTransport(lambda request: httpx.Response(503)),
    )
    monkeypatch.setattr(command.httpx, "Client", lambda **kwargs: client)
    result = command.main(["--persistence", "disabled", "--expected-ref", ARTIFACT_REF])
    output = capsys.readouterr()
    assert result == 1
    assert "Healthcheck" in output.err
    assert API_KEY not in output.out + output.err
    assert output.out == ""


def test_cli_sql_requires_database_path(command):
    with pytest.raises(SystemExit) as error:
        command.main(["--persistence", "sql", "--expected-ref", ARTIFACT_REF])
    assert error.value.code == 2


def test_api_key_environment_overrides_file(command, monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("API_KEY=local-file-key\n", encoding="utf-8")
    for name in ("API_KEY", "api_key"):
        monkeypatch.delenv(name, raising=False)
    assert command.read_api_key(env_file) == "local-file-key"
    monkeypatch.setenv("API_KEY", API_KEY)
    assert command.read_api_key(env_file) == API_KEY


def test_sqlite_reader_supports_podman_only_host(command, monkeypatch):
    """Na hoście bez Dockera smoke powinien odczytać bazę kontenera Podman."""
    import shutil

    def which(executable):
        return "/usr/bin/podman" if executable == "podman" else None

    def run(args, **kwargs):
        if args[0] == "docker":
            raise FileNotFoundError("docker")
        assert args[0] in {"podman", "/usr/bin/podman"}
        assert args[1:4] == ["exec", "api", "python"]
        return subprocess.CompletedProcess(args, 0, stdout="{}")

    monkeypatch.setattr(shutil, "which", which)
    monkeypatch.setattr(command.subprocess, "run", run)
    assert command.read_sqlite_predictions("/var/lib/asi/predictions.sqlite", container="api") == {}


def test_smoke_rejects_incorrect_production_prediction(command, responses, repo_root):
    """Odpowiedź o poprawnym schemacie może nie zgadzać się z modelem v0."""
    release = json.loads(
        (repo_root / "docs/notes/results/sprint-3-production.json").read_text(encoding="utf-8")
    )
    ref = release["artifact_ref"]
    responses[0] = httpx.Response(200, json={**HEALTH, "model_version": ref})
    # Dla SMOKE_PAYLOAD model v0 zwraca yes, około 0.09612177100 (docker/README.md).
    responses[1] = httpx.Response(
        200, json={"prediction": "no", "probability_positive": 0.0, "model_version": ref}
    )
    with response_client(responses, []) as client, pytest.raises(ValueError):
        command.run_smoke(client, api_key=API_KEY, expected_ref=ref, persistence="disabled")
