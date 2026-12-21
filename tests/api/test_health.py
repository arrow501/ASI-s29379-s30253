"""Testy healthchecka, startu aplikacji i zgodności potwierdzenia modelu."""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

import asi_project.api.app as api_module
from asi_project.api.app import create_app
from asi_project.model_package import save_model_package

ARTIFACT_REF = "test-team/test-project/bank-marketing-model:v7"


@pytest.fixture
def model_package(make_api_package, monkeypatch):
    """Przygotowuje potwierdzenie i lekki loader bez treningu ani sieci."""
    package_dir, receipt_path, metadata = make_api_package(ARTIFACT_REF)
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
    package_dir, receipt_path, _, _, loader = model_package
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["artifact_ref"] = artifact_ref
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_ref"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start without a concrete version.")
    loader.assert_not_called()


@pytest.mark.parametrize(
    "requested_ref",
    [
        ARTIFACT_REF,
        ARTIFACT_REF.replace(":v7", ":production"),
        "test-project/bank-marketing-model:latest",
        "bank-marketing-model:v7",
    ],
)
def test_download_receipt_uses_resolved_version(model_package, requested_ref):
    package_dir, receipt_path, _, _, _ = model_package
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["requested_ref"] = requested_ref
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        assert client.get("/healthz").json()["model_version"] == ARTIFACT_REF


@pytest.mark.parametrize(
    "requested_ref",
    [
        ARTIFACT_REF.replace(":v7", ":v0"),
        "bank-marketing-model:v99",
        "other-team/test-project/bank-marketing-model:v7",
        "model:production",
        "bank-marketing-model:v7 ",
        None,
    ],
)
def test_inconsistent_download_receipt_prevents_loading(model_package, requested_ref):
    package_dir, receipt_path, _, _, loader = model_package
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["requested_ref"] = requested_ref
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="requested_ref"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start with an inconsistent download receipt.")
    loader.assert_not_called()


@pytest.mark.parametrize("field", ["git_sha", "data_fingerprint", "package_sha256"])
@pytest.mark.parametrize("mismatch", ["missing", "different"])
def test_receipt_must_match_package_provenance(model_package, field, mismatch):
    package_dir, receipt_path, _, _, _ = model_package
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if mismatch == "missing":
        del receipt[field]
    else:
        receipt[field] = "different-value"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start with mismatched provenance.")


def test_swapped_receipt_with_same_code_and_data_prevents_loading(
    fitted_package, write_receipt, monkeypatch, tmp_path
):
    model, metadata, _, package_dir = fitted_package
    save_model_package(model, metadata, package_dir)
    other = save_model_package(model, {**metadata, "decision_threshold": 0.1}, tmp_path / "other")
    receipt = write_receipt(package_dir, ARTIFACT_REF)
    other_receipt = write_receipt(other, "test-team/test-project/bank-marketing-model:v8")
    receipt.write_bytes(other_receipt.read_bytes())

    loader = Mock()
    monkeypatch.setattr(api_module, "load_model_package", loader)
    with pytest.raises(ValueError, match="checksum mismatch"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start with another package's receipt.")
    loader.assert_not_called()


def test_changed_model_bytes_prevent_loading(saved_package, write_receipt, monkeypatch):
    package_dir, _ = saved_package
    write_receipt(package_dir, ARTIFACT_REF)
    model_path = package_dir / "model" / "pipeline.pkl"
    content = model_path.read_bytes()
    model_path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    loader = Mock()
    monkeypatch.setattr(api_module, "load_model_package", loader)
    with pytest.raises(ValueError, match="checksum mismatch"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not load a changed model.")
    loader.assert_not_called()


def test_loader_failure_prevents_startup(model_package):
    package_dir, _, _, _, loader = model_package
    loader.side_effect = ValueError("Invalid model package.")
    with pytest.raises(ValueError, match="Invalid model package"):
        with TestClient(create_app(package_dir, persistence_mode="disabled")):
            pytest.fail("Application must not start without a valid model.")


def test_separate_applications_do_not_share_model_state(model_package, write_receipt):
    package_dir, _, metadata, model, loader = model_package
    first = create_app(package_dir, persistence_mode="disabled")
    second = create_app(package_dir, persistence_mode="disabled")
    other_model = Mock()
    loader.side_effect = [(model, metadata), (other_model, metadata)]
    with TestClient(first) as first_client:
        other_ref = "test-team/test-project/bank-marketing-model:v8"
        write_receipt(package_dir, other_ref)
        with TestClient(second) as second_client:
            assert first_client.get("/healthz").json()["model_version"] == ARTIFACT_REF
            assert second_client.get("/healthz").json()["model_version"] == other_ref
            assert first.state.model is model
            assert second.state.model is other_model
    assert loader.call_count == 2


def test_real_saved_package_loads_without_training(saved_package, write_receipt, monkeypatch):
    package_dir, _ = saved_package
    write_receipt(package_dir, ARTIFACT_REF)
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
