"""Walidacja kontraktu API bez modelu, bazy i połączenia z W&B."""

import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from asi_project.api.schemas import HealthResponse, PredictionRequest, PredictionResponse


@pytest.fixture
def request_data():
    """Zwraca poprawny pojedynczy rekord zgodny z przykładem w README API."""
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


def test_request_accepts_one_json_record_without_mutating_input(request_data):
    original = deepcopy(request_data)
    record = PredictionRequest.model_validate_json(json.dumps(request_data))
    assert record.model_dump() == original
    assert request_data == original
    assert record.pdays == -1


def test_request_fields_match_project_features(project_config):
    assert set(PredictionRequest.model_fields) == set(project_config.model_features)


@pytest.mark.parametrize(
    "name",
    [
        "age",
        "balance",
        "day",
        "campaign",
        "pdays",
        "previous",
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "poutcome",
    ],
)
def test_missing_field_is_not_the_same_as_explicit_null(request_data, name):
    request_data[name] = None
    assert PredictionRequest.model_validate(request_data).model_dump()[name] is None
    del request_data[name]
    with pytest.raises(ValidationError) as error:
        PredictionRequest.model_validate(request_data)
    assert any(
        item["loc"] == (name,) and item["type"] == "missing" for item in error.value.errors()
    )


def test_all_null_fields_are_accepted(request_data):
    payload = dict.fromkeys(request_data)
    assert PredictionRequest.model_validate(payload).model_dump() == payload


@pytest.mark.parametrize("name", ["y", "duration", "balanse"])
def test_extra_fields_are_rejected(request_data, name):
    request_data[name] = 1
    with pytest.raises(ValidationError) as error:
        PredictionRequest.model_validate(request_data)
    assert any(
        item["loc"] == (name,) and item["type"] == "extra_forbidden"
        for item in error.value.errors()
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("age", 0),
        ("age", -1),
        ("age", "35"),
        ("age", True),
        ("age", 35.5),
        ("day", 0),
        ("day", 32),
        ("day", False),
        ("day", 1.0),
        ("campaign", 0),
        ("campaign", "1"),
        ("campaign", True),
        ("pdays", -2),
        ("pdays", 2**63),
        ("pdays", 10**30),
        ("pdays", 1.5),
        ("pdays", "-1"),
        ("pdays", False),
        ("previous", -1),
        ("previous", True),
        ("previous", "0"),
        ("balance", "1200"),
        ("balance", True),
        ("balance", float("nan")),
        ("balance", float("inf")),
        ("balance", -float("inf")),
    ],
)
def test_invalid_numeric_values_are_rejected(request_data, name, value):
    request_data[name] = value
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(request_data)


@pytest.mark.parametrize(
    "changes",
    [
        {"age": 1},
        {"age": 130},
        {"balance": -1500.5},
        {"balance": 1200},
        {"day": 1},
        {"day": 31},
        {"campaign": 1},
        {"pdays": -1},
        {"pdays": 0},
        {"pdays": 2**63 - 1},
        {"previous": 0},
    ],
)
def test_valid_numeric_boundaries_are_accepted(request_data, changes):
    request_data.update(changes)
    PredictionRequest.model_validate(request_data)


@pytest.mark.parametrize(
    "name,value",
    [
        ("job", "astronaut"),
        ("job", "Technician"),
        ("job", "tehcnician"),
        ("marital", "unknown"),
        ("education", "university.degree"),
        ("default", "unknown"),
        ("housing", "unknown"),
        ("loan", "unknown"),
        ("contact", "email"),
        ("month", "banan"),
        ("poutcome", "pending"),
        ("job", 1),
        ("month", True),
        ("contact", ["cellular"]),
    ],
)
def test_categories_outside_bank_full_contract_are_rejected(request_data, name, value):
    request_data[name] = value
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(request_data)


@pytest.mark.parametrize("name", ["job", "education", "contact", "poutcome"])
def test_unknown_is_only_an_explicit_allowed_category(request_data, name):
    request_data[name] = "unknown"
    assert PredictionRequest.model_validate(request_data).model_dump()[name] == "unknown"


@pytest.mark.parametrize(
    "name,value",
    [
        ("job", " technician "),
        ("month", " may "),
        ("marital", " married "),
        ("job", ""),
        ("education", "   "),
        ("contact", "\t"),
    ],
)
def test_shared_normalization_accepts_spaces_without_changing_original_payload(
    request_data, name, value
):
    request_data[name] = value
    original = deepcopy(request_data)
    assert PredictionRequest.model_validate(request_data).model_dump() == original
    assert request_data == original


@pytest.mark.parametrize("shape", ["list", "envelope"])
def test_batch_and_data_envelope_are_rejected(request_data, shape):
    payload = [request_data] if shape == "list" else {"data": request_data}
    with pytest.raises(ValidationError):
        PredictionRequest.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize("label", ["yes", "no"])
@pytest.mark.parametrize("probability", [0, 0.18, 1])
def test_prediction_response_accepts_labels_and_probability_boundaries(label, probability):
    response = PredictionResponse(
        prediction=label, probability_positive=probability, model_version="model:v0"
    )
    assert json.loads(response.model_dump_json())["prediction"] == label


@pytest.mark.parametrize(
    "changes",
    [
        {"probability_positive": -0.01},
        {"probability_positive": 1.01},
        {"probability_positive": float("nan")},
        {"probability_positive": float("inf")},
        {"probability_positive": True},
        {"probability_positive": "0.18"},
        {"prediction": 1},
        {"prediction": "maybe"},
        {"model_version": ""},
        {"model_version": "   "},
        {"model_version": None},
        {"unexpected": 1},
    ],
)
def test_prediction_response_rejects_invalid_results(changes):
    payload = {"prediction": "yes", "probability_positive": 0.18, "model_version": "model:v0"}
    payload.update(changes)
    with pytest.raises(ValidationError):
        PredictionResponse.model_validate(payload)


@pytest.mark.parametrize("mode", ["disabled", "sql"])
def test_health_response_reports_supported_persistence_modes(mode):
    response = HealthResponse(status="ok", model_version="model:v0", persistence=mode)
    assert response.persistence == mode


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "broken"},
        {"persistence": "memory"},
        {"model_version": ""},
        {"model_version": "   "},
        {"unexpected": 1},
    ],
)
def test_health_response_rejects_invalid_fields(changes):
    payload = {"status": "ok", "model_version": "model:v0", "persistence": "disabled"}
    payload.update(changes)
    with pytest.raises(ValidationError):
        HealthResponse.model_validate(payload)
