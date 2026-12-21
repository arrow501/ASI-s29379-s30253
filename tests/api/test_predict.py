"""Predykcja HTTP: kontrakt, wspólne przetwarzanie, próg i brak ponownego treningu."""

import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from importlib.metadata import version
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

import asi_project.api.app as api_module
from asi_project.api.app import create_app
from asi_project.api.settings import ApiSettings
from asi_project.data import normalize_input
from asi_project.metrics import compute_metrics
from asi_project.model import build_baseline_pipeline
from asi_project.model_package import predict_model_package, save_model_package
from asi_project.provenance import data_fingerprint

ARTIFACT_REF = "test-team/test-project/bank-marketing-model:v7"


@pytest.fixture
def request_data():
    """Zwraca poprawne wejście odpowiadające kontraktowi API."""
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
def metadata(project_config):
    """Przygotowuje kompletne metadane testowe bez treningu modelu."""
    return {
        "model_kind": "sklearn",
        "model_files": ["pipeline.pkl"],
        "dataset_id": "bank_marketing",
        "numeric_features": list(project_config.numeric_features),
        "categorical_features": list(project_config.categorical_features),
        "target": "y",
        "negative_class": "no",
        "positive_class": "yes",
        "decision_threshold": 0.07,
        "metrics": {"validation": dict.fromkeys(["accuracy", "precision", "recall", "f1"], 0.0)},
        "git_sha": "a" * 40,
        "git_dirty": False,
        "data_fingerprint": "b" * 64,
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")}
        | {"python": "3.11"},
    }


def write_receipt(package_dir, metadata):
    """Zapisuje testowe potwierdzenie pasujące do wskazanych metadanych."""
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


@pytest.fixture
def api_model(tmp_path, monkeypatch, metadata):
    """Podstawia wyłącznie loader; predykcja nadal używa rzeczywistej funkcji S3."""
    package_dir = tmp_path / "model-package"
    package_dir.mkdir()
    write_receipt(package_dir, metadata)
    model = Mock()
    model.classes_ = np.array([0, 1])
    model.predict_proba.side_effect = lambda frame: np.tile([0.82, 0.18], (len(frame), 1))
    model.fit.side_effect = AssertionError("HTTP prediction must not train.")
    model.predict.side_effect = AssertionError("Use the stored threshold, not native predict.")
    loader = Mock(return_value=(model, metadata))
    monkeypatch.setattr(api_module, "load_model_package", loader)
    return package_dir, model, metadata, loader


def test_predict_returns_original_label_probability_and_loaded_version(api_model, request_data):
    package_dir, model, _, loader = api_model
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
        assert response.status_code == 200
        assert response.json() == {
            "prediction": "yes",
            "probability_positive": 0.18,
            "model_version": ARTIFACT_REF,
        }
        assert client.get("/healthz").json()["model_version"] == ARTIFACT_REF
    loader.assert_called_once()
    model.fit.assert_not_called()
    model.predict.assert_not_called()


@pytest.mark.parametrize(
    "probability,threshold,label",
    [
        (0.18, 0.07, "yes"),
        (0.05, 0.07, "no"),
        (0.07, 0.07, "yes"),
        (0.5, 0.8, "no"),
        (0.8, 0.8, "yes"),
        (0.0, 0.0, "yes"),
        (1.0, 1.0, "yes"),
        (0.0716695857, 0.0716695858, "no"),
    ],
)
def test_predict_applies_stored_threshold_without_rounding(
    api_model, request_data, probability, threshold, label
):
    package_dir, model, metadata, _ = api_model
    metadata["decision_threshold"] = threshold
    model.predict_proba.side_effect = lambda frame: np.tile(
        [1 - probability, probability], (len(frame), 1)
    )
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 200
    assert response.json()["prediction"] == label
    assert response.json()["probability_positive"] == probability
    model.predict.assert_not_called()


def test_positive_probability_follows_class_labels_not_column_position(api_model, request_data):
    package_dir, model, _, _ = api_model
    model.classes_ = np.array([1, 0])
    model.predict_proba.side_effect = lambda frame: np.tile([0.18, 0.82], (len(frame), 1))
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 200
    assert response.json()["probability_positive"] == 0.18
    assert response.json()["prediction"] == "yes"


def test_predict_reuses_model_between_requests(api_model, request_data):
    package_dir, model, _, loader = api_model
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        for _ in range(3):
            assert (
                client.post(
                    "/predict", headers={"X-API-Key": "test-api-key"}, json=request_data
                ).status_code
                == 200
            )
            assert client.get("/healthz").status_code == 200
    loader.assert_called_once()
    assert model.predict_proba.call_count == 3
    model.fit.assert_not_called()


def test_predict_uses_shared_normalization_and_feature_order(api_model, request_data, monkeypatch):
    package_dir, model, metadata, _ = api_model
    request_data.update({"job": " technician ", "education": "   ", "pdays": -1})
    original = deepcopy(request_data)
    shared_predict = Mock(wraps=predict_model_package)
    monkeypatch.setattr(api_module, "predict_model_package", shared_predict)
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 200
    shared_predict.assert_called_once()
    raw_frame = shared_predict.call_args.args[2]
    assert raw_frame.at[0, "job"] == " technician "
    assert raw_frame.at[0, "pdays"] == -1
    frame = model.predict_proba.call_args.args[0]
    assert list(frame.columns) == metadata["numeric_features"] + metadata["categorical_features"]
    assert frame.index.tolist() == [0]
    assert frame.at[0, "job"] == "technician"
    assert pd.isna(frame.at[0, "education"])
    assert pd.isna(frame.at[0, "pdays"])
    assert "y" not in frame and "duration" not in frame
    assert request_data == original


def test_all_missing_values_preserve_one_prediction(api_model, request_data):
    package_dir, model, _, _ = api_model
    payload = dict.fromkeys(request_data)
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=payload)
    assert response.status_code == 200
    frame = model.predict_proba.call_args.args[0]
    assert len(frame) == 1 and frame.isna().all().all()


@pytest.mark.parametrize(
    "change",
    [
        {"age": "35"},
        {"age": True},
        {"age": -1},
        {"day": 32},
        {"pdays": -2},
        {"pdays": 2**63},
        {"pdays": 10**30},
        {"month": "banan"},
        {"job": "tehcnician"},
        {"marital": "unknown"},
        {"y": "yes"},
        {"duration": 10},
    ],
)
def test_invalid_request_returns_422_without_prediction(api_model, request_data, change):
    package_dir, model, _, _ = api_model
    request_data.update(change)
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 422
    model.predict_proba.assert_not_called()


@pytest.mark.parametrize("shape", ["missing", "list", "envelope", "string", "null"])
def test_wrong_payload_shape_returns_422_without_prediction(api_model, request_data, shape):
    package_dir, model, _, _ = api_model
    if shape == "missing":
        del request_data["age"]
        payload = request_data
    elif shape == "list":
        payload = [request_data]
    elif shape == "envelope":
        payload = {"data": request_data}
    elif shape == "string":
        payload = "not an object"
    else:
        payload = None
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post(
            "/predict",
            content=json.dumps(payload),
            headers={"Content-Type": "application/json", "X-API-Key": "test-api-key"},
        )
    assert response.status_code == 422
    model.predict_proba.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("age", 10**400),
        ("campaign", 2**63),
        ("previous", 10**400),
        ("balance", float("nan")),
        ("balance", float("inf")),
        ("balance", -float("inf")),
        ("balance", 10**400),
    ],
)
def test_invalid_numeric_json_returns_422_without_prediction(api_model, request_data, field, value):
    package_dir, model, _, _ = api_model
    request_data[field] = value
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post(
            "/predict",
            content=json.dumps(request_data),
            headers={"Content-Type": "application/json", "X-API-Key": "test-api-key"},
        )
    assert response.status_code == 422
    assert any(item["loc"] == ["body", field] for item in response.json()["detail"])
    model.predict_proba.assert_not_called()


def test_malformed_json_returns_422_without_prediction(api_model):
    package_dir, model, _, _ = api_model
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post(
            "/predict",
            content="{invalid",
            headers={"Content-Type": "application/json", "X-API-Key": "test-api-key"},
        )
    assert response.status_code == 422
    model.predict_proba.assert_not_called()


def test_backend_failure_returns_generic_500(api_model, request_data):
    package_dir, model, _, _ = api_model
    model.predict_proba.side_effect = RuntimeError("Private backend details and paths.")
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
        assert client.get("/healthz").status_code == 200
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed."}
    assert "Private backend" not in response.text


@pytest.mark.parametrize(
    "probabilities",
    [
        [[float("nan"), float("nan")]],
        [[-0.1, 1.1]],
        [[0.9, 0.9]],
        [[0.8, 0.2], [0.7, 0.3]],
        [0.8, 0.2],
    ],
)
def test_invalid_model_probabilities_return_500(api_model, request_data, probabilities):
    package_dir, model, _, _ = api_model
    model.predict_proba.side_effect = None
    model.predict_proba.return_value = np.array(probabilities)
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed."}


@pytest.mark.parametrize(
    "bad_result", ["empty", "extra_row", "wrong_index", "missing_column", "label"]
)
def test_broken_shared_result_is_not_silently_truncated(
    api_model, request_data, monkeypatch, bad_result
):
    package_dir, _, _, _ = api_model
    frame = pd.DataFrame({"prediction": ["yes"], "probability_positive": [0.18]})
    if bad_result == "empty":
        frame = frame.iloc[:0]
    elif bad_result == "extra_row":
        frame = pd.concat([frame, frame], ignore_index=True)
    elif bad_result == "wrong_index":
        frame.index = [9]
    elif bad_result == "missing_column":
        frame = frame.drop(columns="prediction")
    else:
        frame.loc[0, "prediction"] = "invalid"
    monkeypatch.setattr(api_module, "predict_model_package", Mock(return_value=frame))
    with TestClient(create_app(package_dir, persistence_mode="disabled")) as client:
        response = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=request_data)
    assert response.status_code == 500


@pytest.mark.parametrize("mode", ["disabled", "sql"])
def test_real_package_prediction_matches_common_loader_without_refit(
    tmp_path, project_config, request_data, metadata, monkeypatch, mode
):
    # Trening odbywa się tylko przy przygotowaniu testowego pakietu.
    raw = pd.DataFrame(
        [dict(request_data, age=20 + i * 5, balance=-200 + i * 100) for i in range(8)]
    )
    y = pd.Series([0, 1] * 4)
    model = build_baseline_pipeline(
        project_config.numeric_features, project_config.categorical_features
    ).fit(normalize_input(raw), y)
    metadata["decision_threshold"] = 0.2
    metadata["data_fingerprint"] = data_fingerprint(raw)
    metadata["metrics"] = {
        "validation": compute_metrics(y, model.predict_proba(normalize_input(raw))[:, 1] >= 0.2)
    }
    package_dir = tmp_path / "real-package"
    save_model_package(model, metadata, package_dir)
    write_receipt(package_dir, metadata)
    payload = dict(request_data, job=" technician ", pdays=-1)
    expected = predict_model_package(model, metadata, pd.DataFrame([payload])).iloc[0]
    fit = Mock(side_effect=AssertionError("Requests must not train."))
    monkeypatch.setattr(Pipeline, "fit", fit)
    database = tmp_path / "real-predictions.sqlite"
    settings = ApiSettings(
        MODEL_PACKAGE_PATH=package_dir,
        PERSISTENCE_MODE=mode,
        DATABASE_URL=f"sqlite:///{database.as_posix()}",
    )
    with TestClient(create_app(settings=settings)) as client:
        first = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=payload)
        second = client.post("/predict", headers={"X-API-Key": "test-api-key"}, json=payload)
    assert first.status_code == 200 and second.status_code == 200
    assert first.json() == second.json()
    assert first.json()["prediction"] == expected["prediction"]
    assert first.json()["probability_positive"] == pytest.approx(
        expected["probability_positive"], rel=0, abs=1e-12
    )
    assert first.json()["model_version"] == ARTIFACT_REF
    fit.assert_not_called()

    if mode == "sql":
        with closing(sqlite3.connect(database)) as connection:
            records = connection.execute(
                "SELECT input_payload, prediction, probability_positive, model_version FROM predictions"
            ).fetchall()
        assert len(records) == 2
        for record in records:
            assert json.loads(record[0]) == payload
            assert record[1:] == (
                first.json()["prediction"],
                first.json()["probability_positive"],
                ARTIFACT_REF,
            )
    else:
        assert not database.exists()
