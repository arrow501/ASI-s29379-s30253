"""Sprawdzenie zapisu SQL przez niezależny od ORM odczyt SQLite."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from uuid import UUID

import pytest
from sqlalchemy import event
from sqlalchemy.exc import OperationalError

from asi_project.api.repository import PersistenceError, PredictionRecord
from asi_project.api.sql_repository import SqlPredictionRepository


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "predictions.sqlite"
    url = f"sqlite:///{path.as_posix()}"
    repository = SqlPredictionRepository(url)
    try:
        yield path, url, repository
    finally:
        repository.close()


@pytest.fixture
def record():
    return PredictionRecord(
        {"age": 35, "balance": -100, "pdays": -1, "job": " technician ", "education": None},
        "yes",
        0.187654321,
        "team/project/model:v7",
    )


def read_rows(path):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(
            "SELECT id, created_at, input_payload, prediction, probability_positive, model_version "
            "FROM predictions"
        ).fetchall()


def test_record_survives_reopen(database, record):
    path, url, repository = database
    before = datetime.now(UTC)
    assert repository.save_prediction(record) is None
    after = datetime.now(UTC)
    repository.close()
    original_rows = read_rows(path)
    assert len(original_rows) == 1
    reopened = SqlPredictionRepository(url)
    try:
        reopened.save_prediction(record)
    finally:
        reopened.close()
    rows = read_rows(path)
    assert len(rows) == 2
    assert len({row[0] for row in rows}) == 2
    assert original_rows[0] in rows
    identifier, timestamp, payload, label, probability, version = original_rows[0]
    assert UUID(identifier).version == 4
    assert before <= datetime.fromisoformat(timestamp).replace(tzinfo=UTC) <= after
    assert json.loads(payload) == record.input_payload
    assert (label, probability, version) == ("yes", 0.187654321, "team/project/model:v7")


def test_failed_commit_rolls_back_and_next_save_succeeds(database, record):
    path, _, repository = database

    def fail_commit(connection):
        assert connection.exec_driver_sql("SELECT COUNT(*) FROM predictions").scalar_one() == 1
        raise OperationalError("commit", None, RuntimeError("private failure"))

    event.listen(repository._engine, "commit", fail_commit)
    try:
        with pytest.raises(PersistenceError, match="Prediction persistence failed"):
            repository.save_prediction(record)
    finally:
        event.remove(repository._engine, "commit", fail_commit)
    assert read_rows(path) == []
    repository.save_prediction(record)
    assert len(read_rows(path)) == 1


def disable_busy_wait(connection, *_):
    connection.execute("PRAGMA busy_timeout = 0").close()


def test_concurrent_writes(database, record):
    path, _, repository = database
    event.listen(repository._engine, "checkout", disable_busy_wait)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(repository.save_prediction, [record] * 16))
    rows = read_rows(path)
    assert len(rows) == len({row[0] for row in rows}) == 16
    assert all(json.loads(row[2]) == record.input_payload for row in rows)
    assert all(row[3:] == ("yes", 0.187654321, "team/project/model:v7") for row in rows)


@pytest.mark.parametrize(
    "url",
    [
        "invalid",
        "sqlite://",
        "sqlite:///:memory:",
        "postgresql://user:secret@localhost/db",
        "sqlite:///:memory:?cache=shared",
        "sqlite:///file:memdb?mode=memory&uri=true",
        "sqlite://host:secret/db",
    ],
)
def test_unsupported_url(url):
    with pytest.raises(ValueError) as error:
        SqlPredictionRepository(url)
    assert "secret" not in str(error.value)


def test_database_initialization_failure(tmp_path):
    with pytest.raises(PersistenceError, match="Database initialization failed"):
        SqlPredictionRepository(f"sqlite:///{tmp_path.as_posix()}/missing/db.sqlite")


def test_close_disposes_connections(database, record):
    _, _, repository = database
    connections = []
    event.listen(repository._engine, "close", lambda connection, _: connections.append(connection))
    repository.save_prediction(record)
    repository.close()
    assert len(connections) == 1


def test_external_writer_lock_reports_failure_and_recovers(database, record):
    path, _, repository = database
    event.listen(repository._engine, "checkout", disable_busy_wait)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        with pytest.raises(PersistenceError) as error:
            repository.save_prediction(record)
        assert isinstance(error.value.__context__.orig, sqlite3.OperationalError)
        assert error.value.__context__.orig.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert read_rows(path) == []
    repository.save_prediction(record)
    assert len(read_rows(path)) == 1
