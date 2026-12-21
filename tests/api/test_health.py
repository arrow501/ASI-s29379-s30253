"""Testy healthchecka, startu aplikacji i zgodności potwierdzenia modelu."""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

import asi_project.api.app as api_module
from asi_project.api.app import create_app

ARTIFACT_REF = "test-team/test-project/bank-marketing-model:v7"


@pytest.fixture
def model_package(tmp_path, monkeypatch):
    """Przygotowuje potwierdzenie i lekki loader bez treningu ani sieci."""
    package_dir = tmp_path / "model-package"
    package_dir.mkdir()
    metadata = {"git_sha": "a" * 40, "data_fingerprint": "b" * 64}
    receipt_path = tmp_path / "model-package.wandb.json"
    receipt = {"artifact_ref": ARTIFACT_REF, **metadata}
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    model = Mock()
    model.fit.side_effect = AssertionError("Healthcheck must not train.")
    model.predict.side_effect = AssertionError("Healthcheck must not predict.")
    model.predict_proba.side_effect = AssertionError("Healthcheck must not predict.")
    loader = Mock(return_value=(model, metadata))
    monkeypatch.setattr(api_module, "load_model_package", loader)
    return package_dir, receipt_path, metadata, model, loader


def test_health_is_public_and_returns_loaded_version_without_predicting(model_package):
    package_dir, _, metadata, model, loader = model_package
    application = create_app(package_dir, persistence_mode="disabled")
    loader.assert_not_called()

    with TestClient(application) as client:
        for _ in range(3):
            response = client.get("/healthz")
            assert response.status_code == 200
            assert response.json() == {
                "status": "ok",
                "model_version": ARTIFACT_REF,
                "persistence": "disabled",
            }
        assert application.state.model is model
        assert application.state.model_metadata == metadata
        loader.assert_called_once_with(package_dir.resolve())
        model.fit.assert_not_called()
        model.predict.assert_not_called()
        model.predict_proba.assert_not_called()

    assert application.state.model is None
    assert application.state.model_metadata is None


def test_health_uses_version_from_startup_even_if_receipt_changes(model_package):
    package_dir, receipt_path, _, _, loader = model_package
    application = create_app(package_dir, persistence_mode="disabled")
    with TestClient(application) as client:
        receipt_path.write_text("invalid JSON", encoding="utf-8")
        assert client.get("/healthz").json()["model_version"] == ARTIFACT_REF
    loader.assert_called_once()


def test_startup_reads_env_and_healthcheck_needs_no_header(model_package, monkeypatch):
    package_dir, _, _, _, loader = model_package
    monkeypatch.setenv("MODEL_PACKAGE_PATH", str(package_dir))
    monkeypatch.setenv("PERSISTENCE_MODE", "disabled")
    monkeypatch.setenv("API_KEY", "env-key")
    with TestClient(create_app()) as client:
        assert client.get("/healthz").status_code == 200
    loader.assert_called_once_with(package_dir.resolve())


def test_explicit_configuration_overrides_environment(model_package, monkeypatch):
    package_dir, _, _, _, _ = model_package
    monkeypatch.setenv("MODEL_PACKAGE_PATH", "nonexistent-package")
    monkeypatch.setenv("PERSISTENCE_MODE", "sql")
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        assert client.get("/healthz").status_code == 200


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_package_configuration_prevents_startup(value, monkeypatch):
    monkeypatch.delenv("MODEL_PACKAGE_PATH", raising=False)
    with pytest.raises(ValueError, match="MODEL_PACKAGE_PATH"):
        with TestClient(create_app(value, persistence_mode="disabled")):
            pytest.fail("Application must not start without a package.")


@pytest.mark.parametrize("mode", ["sql", "memory", "", "DISABLED"])
def test_unsupported_persistence_prevents_startup(model_package, mode):
    package_dir, _, _, _, loader = model_package
    expected_error = "DATABASE_URL" if mode == "sql" else "PERSISTENCE_MODE"
    with pytest.raises(ValueError, match=expected_error):
        with TestClient(create_app(package_dir, persistence_mode=mode)):
            pytest.fail("Application must not start with unsupported persistence.")
    loader.assert_not_called()


def test_missing_receipt_prevents_startup(model_package):
    package_dir, receipt_path, _, _, loader = model_package
    receipt_path.unlink()
    with pytest.raises(ValueError, match="receipt"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start without a receipt.")
    loader.assert_not_called()


@pytest.mark.parametrize("contents", ["invalid JSON", "[]", "null"])
def test_invalid_receipt_prevents_startup(model_package, contents):
    package_dir, receipt_path, _, _, loader = model_package
    receipt_path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="receipt"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start with an invalid receipt.")
    loader.assert_not_called()


@pytest.mark.parametrize(
    "artifact_ref",
    [
        None,
        "",
        "team/project/model:production",
        "team/project/model:latest",
        "model:v7",
        "team/project/model:v7 ",
        "team/project/model:vbad",
        7,
    ],
)
def test_aliases_and_malformed_versions_prevent_startup(model_package, artifact_ref):
    package_dir, receipt_path, metadata, _, loader = model_package
    receipt_path.write_text(
        json.dumps({"artifact_ref": artifact_ref, **metadata}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="artifact_ref"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start without a concrete version.")
    loader.assert_not_called()


@pytest.mark.parametrize("field", ["git_sha", "data_fingerprint"])
@pytest.mark.parametrize("mismatch", ["missing", "different"])
def test_receipt_must_match_package_provenance(model_package, field, mismatch):
    package_dir, receipt_path, metadata, _, _ = model_package
    receipt = {"artifact_ref": ARTIFACT_REF, **metadata}
    if mismatch == "missing":
        del receipt[field]
    else:
        receipt[field] = "different-value"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start with mismatched provenance.")


def test_loader_failure_prevents_startup(model_package):
    package_dir, _, _, _, loader = model_package
    loader.side_effect = ValueError("Invalid model package.")
    with pytest.raises(ValueError, match="Invalid model package"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start without a valid model.")


def test_separate_applications_do_not_share_model_state(model_package):
    package_dir, receipt_path, metadata, model, loader = model_package
    first = create_app(package_dir, persistence_mode="disabled")
    second = create_app(package_dir, persistence_mode="disabled")
    other_model = Mock()
    loader.side_effect = [(model, metadata), (other_model, metadata)]
    with TestClient(first) as first_client:
        other_ref = "test-team/test-project/bank-marketing-model:v8"
        receipt_path.write_text(
            json.dumps({"artifact_ref": other_ref, **metadata}), encoding="utf-8"
        )
        with TestClient(second) as second_client:
            assert first_client.get("/healthz").json()["model_version"] == ARTIFACT_REF
            assert second_client.get("/healthz").json()["model_version"] == other_ref
            assert first.state.model is model
            assert second.state.model is other_model
    assert loader.call_count == 2


def test_real_saved_package_loads_without_training(saved_package, monkeypatch):
    package_dir, _ = saved_package
    metadata = json.loads((package_dir / "metadata.json").read_text(encoding="utf-8"))
    receipt_path = package_dir.parent / f"{package_dir.name}.wandb.json"
    receipt_path.write_text(
        json.dumps(
            {
                "artifact_ref": ARTIFACT_REF,
                "git_sha": metadata["git_sha"],
                "data_fingerprint": metadata["data_fingerprint"],
            }
        ),
        encoding="utf-8",
    )
    fit = Mock(side_effect=AssertionError("Startup must not train."))
    monkeypatch.setattr(Pipeline, "fit", fit)
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        assert client.get("/healthz").json() == {
            "status": "ok",
            "model_version": ARTIFACT_REF,
            "persistence": "disabled",
        }
        assert isinstance(client.app.state.model, Pipeline)
    fit.assert_not_called()
