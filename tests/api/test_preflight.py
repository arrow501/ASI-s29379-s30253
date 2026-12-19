"""Sprawdzenie współpracy bibliotek S4 przed implementacją właściwego API."""

import sqlite3
from contextlib import closing
from importlib.metadata import version

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic_settings import BaseSettings
from sqlalchemy import create_engine, text


def test_s4_dependencies_match_preflight_pins(repo_root):
    requirements = repo_root / "requirements" / "preflight-s4.txt"
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            package, expected = line.split("==")
            assert version(package) == expected, package


def test_http_settings_and_sqlite_work_together(tmp_path, monkeypatch):
    class Settings(BaseSettings):
        database_url: str

    database = tmp_path / "preflight.sqlite"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database.as_posix()}")
    engine = create_engine(Settings().database_url)
    app = FastAPI()

    @app.get("/probe")
    def probe():
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE probe (value INTEGER NOT NULL)"))
            connection.execute(text("INSERT INTO probe VALUES (42)"))
        return {"status": "ok"}

    try:
        with TestClient(app) as client:
            response = client.get("/probe")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
    finally:
        engine.dispose()
    assert database.is_file()
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT value FROM probe").fetchall() == [(42,)]
