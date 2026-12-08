"""Tests for the FastAPI app (api.py + schemas.py), through FastAPI's TestClient."""

import pandas as pd
import pytest

from churnguard.schemas import BANK_EXAMPLE, MAX_CUSTOMERS_PER_REQUEST, TELCO_EXAMPLE

EXAMPLES = {"telco": TELCO_EXAMPLE, "bank": BANK_EXAMPLE}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models_loaded": ["bank", "telco"]}


def test_models_lists_each_model_with_its_threshold(client, predictors):
    response = client.get("/models")
    assert response.status_code == 200
    by_name = {model["dataset"]: model for model in response.json()}
    assert set(by_name) == {"telco", "bank"}
    for name, info in by_name.items():
        assert info["threshold"] == predictors[name].threshold


@pytest.mark.parametrize("name", ["telco", "bank"])
def test_api_matches_the_predictor(name, client, predictors):
    """The API adds nothing and loses nothing: same numbers as calling the model directly."""
    response = client.post(f"/predict/{name}", json={"customers": [EXAMPLES[name]]})

    assert response.status_code == 200
    body = response.json()
    assert body["dataset"] == name
    expected = predictors[name].predict(pd.DataFrame([EXAMPLES[name]]))
    assert body["predictions"] == expected


def test_predictions_keep_the_request_order(client):
    loyal = {**TELCO_EXAMPLE, "Contract": "Two year", "tenure": 60, "TotalCharges": 5700.0}
    response = client.post("/predict/telco", json={"customers": [TELCO_EXAMPLE, loyal, TELCO_EXAMPLE]})

    first, second, third = response.json()["predictions"]
    assert first == third  # same customer -> same answer
    assert second["churn_probability"] < first["churn_probability"]  # loyal customer is safer


def _telco(**changes):
    """The Telco example with some fields changed; a value of None removes that field."""
    customer = {**TELCO_EXAMPLE, **changes}
    return {key: value for key, value in customer.items() if value is not None}


@pytest.mark.parametrize(
    ("customers", "bad_field"),
    [
        ([_telco(Contract="Weekly")], "Contract"),        # category the model never saw
        ([_telco(tenure=-1)], "tenure"),                  # impossible number
        ([_telco(MonthlyCharges="cheap")], "MonthlyCharges"),  # not a number
        ([_telco(Tenure=5)], "Tenure"),                   # misspelled / unknown field
        ([_telco(gender=None)], "gender"),                # missing field
        ([], "customers"),                                # empty list
        ([TELCO_EXAMPLE] * (MAX_CUSTOMERS_PER_REQUEST + 1), "customers"),  # too many
    ],
    ids=["unknown-category", "negative", "not-a-number", "extra-field", "missing-field",
         "empty-list", "too-many"],
)
def test_bad_input_is_rejected_with_422(client, customers, bad_field):
    response = client.post("/predict/telco", json={"customers": customers})

    assert response.status_code == 422  # "Unprocessable Content": the request was understood but invalid
    # Each error has a "loc" (location), e.g. ["body", "customers", 0, "Contract"].
    error_locations = [error["loc"] for error in response.json()["detail"]]
    assert any(bad_field in location for location in error_locations)


def test_telco_customer_is_rejected_by_the_bank_endpoint(client):
    response = client.post("/predict/bank", json={"customers": [TELCO_EXAMPLE]})
    assert response.status_code == 422
