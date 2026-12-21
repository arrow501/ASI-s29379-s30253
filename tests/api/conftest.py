"""Izolacja konfiguracji oraz testowe pakiety i potwierdzenia API."""

import json

import pytest

from asi_project.provenance import artifact_inventory


@pytest.fixture
def write_receipt():
    """Tworzy potwierdzenie na podstawie zawartości zapisanego pakietu."""

    def write(package_dir, artifact_ref):
        metadata = json.loads((package_dir / "metadata.json").read_text(encoding="utf-8"))
        receipt = {
            "artifact_ref": artifact_ref,
            "git_sha": metadata["git_sha"],
            "data_fingerprint": metadata["data_fingerprint"],
            "package_sha256": artifact_inventory(package_dir)["sha256"],
        }
        path = package_dir.parent / f"{package_dir.name}.wandb.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        return path

    return write


@pytest.fixture
def make_api_package(tmp_path, write_receipt):
    """Zapisuje metadane z prawdziwą sumą do testów z podstawionym loaderem."""

    def make(artifact_ref, metadata=None):
        if metadata is None:
            metadata = {"git_sha": "a" * 40, "data_fingerprint": "b" * 64}
        package_dir = tmp_path / "model-package"
        package_dir.mkdir()
        (package_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return package_dir, write_receipt(package_dir, artifact_ref), metadata

    return make


@pytest.fixture(autouse=True)
def isolate_api_configuration(monkeypatch, tmp_path):
    """Zapewnia własny katalog roboczy i czyste zmienne dla każdego testu API."""
    for name in ("MODEL_PACKAGE_PATH", "PERSISTENCE_MODE", "DATABASE_URL", "API_KEY", "PORT"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("API_KEY", "test-api-key")
