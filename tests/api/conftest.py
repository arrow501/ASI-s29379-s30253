"""Izoluje testy API od lokalnego .env oraz konfiguracji powłoki użytkownika."""

import pytest


@pytest.fixture(autouse=True)
def isolate_api_configuration(monkeypatch, tmp_path):
    """Zapewnia własny katalog roboczy i czyste zmienne dla każdego testu API."""
    for name in ("MODEL_PACKAGE_PATH", "PERSISTENCE_MODE", "DATABASE_URL", "API_KEY", "PORT"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("API_KEY", "test-api-key")
