"""Shared test setup. pytest loads this file automatically (the name `conftest.py` is special).

A "fixture" is a function whose return value pytest passes to any test that names it as an
argument, e.g. `def test_x(client): ...` gets the TestClient below.

scope="session": built once for the whole test run, then reused. Loading the models and
starting the app takes a few seconds, so doing it once keeps the tests fast.
"""

import pytest
from fastapi.testclient import TestClient

from churnguard.api import app
from churnguard.config import DATASETS
from churnguard.data import load_dataset
from churnguard.predict import ChurnPredictor


@pytest.fixture(scope="session")
def predictors() -> dict[str, ChurnPredictor]:
    """The saved final model of each dataset: {"telco": ChurnPredictor, "bank": ...}."""
    return {name: ChurnPredictor.from_saved(name) for name in DATASETS}


@pytest.fixture(scope="session")
def datasets() -> dict:
    """{"telco": (X_train, X_test, y_train, y_test), "bank": (...)}: the same split as training."""
    return {name: load_dataset(name) for name in DATASETS}


@pytest.fixture(scope="session")
def client():
    """Calls the API in-process: no real server or network needed.

    The `with` block runs the app's lifespan, so the models are loaded exactly as in production.
    `yield` hands the client to the tests; the code after it (closing) runs when they finish.
    """
    with TestClient(app) as test_client:
        yield test_client
