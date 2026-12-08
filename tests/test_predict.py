"""Tests for the saved models and ChurnPredictor (predict.py)."""

import pytest
from sklearn.metrics import roc_auc_score

from churnguard import predict
from churnguard.config import DATASETS
from churnguard.predict import load_bundle

DATASET_NAMES = list(DATASETS)


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_saved_bundle_has_everything_the_api_needs(name):
    bundle = load_bundle(name)
    assert {"dataset", "model", "threshold", "feature_columns", "costs", "test_metrics"} <= set(bundle)
    assert bundle["dataset"] == name
    assert 0.05 <= bundle["threshold"] <= 0.95  # inside the range Day 5 searched
    assert bundle["feature_columns"] == DATASETS[name].feature_columns


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_saved_model_still_ranks_churners_well(name, predictors, datasets):
    """A quality guard: if a package upgrade or a code change breaks the model, this fails.

    Day 5 measured test ROC-AUC 0.848 (Telco) and 0.864 (Bank); 0.80 leaves room for noise.
    """
    _, X_test, _, y_test = datasets[name]
    probability = predictors[name].model.predict_proba(X_test)[:, 1]
    assert roc_auc_score(y_test, probability) > 0.80


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_predict_returns_one_consistent_result_per_customer(name, predictors, datasets):
    predictor = predictors[name]
    X = datasets[name][1].head(20)

    results = predictor.predict(X)

    assert len(results) == len(X)
    for result in results:
        assert 0 <= result["churn_probability"] <= 1
        assert result["will_churn"] == (result["churn_probability"] >= predictor.threshold)
        assert len(result["top_reasons"]) == 3


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_column_order_does_not_matter(name, predictors, datasets):
    # The API builds its table from JSON, whose key order we don't control.
    predictor = predictors[name]
    X = datasets[name][1].head(10)
    reversed_columns = X[X.columns[::-1]]
    assert predictor.predict(reversed_columns) == predictor.predict(X)


def test_missing_model_file_gives_a_helpful_error(monkeypatch, tmp_path):
    # monkeypatch swaps MODELS_DIR for an empty temporary folder, only during this test.
    monkeypatch.setattr(predict, "MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="train_final.py"):
        load_bundle("telco")
