"""Unit tests for the SHAP explanations (explain.py), run on the saved models."""

import numpy as np
import pytest

from churnguard.config import DATASETS

# Run every test in this file once per dataset: test_x[telco], test_x[bank].
pytestmark = pytest.mark.parametrize("name", list(DATASETS))

N_CUSTOMERS = 50  # a slice of the test set is enough and keeps the tests fast


def test_every_preprocessed_column_belongs_to_exactly_one_original_column(name, predictors):
    explainer = predictors[name].explainer
    positions = sorted(p for _, group in explainer.groups for p in group)
    # e.g. Contract -> 3 one-hot columns: each position appears once, none skipped or repeated.
    assert positions == list(range(len(explainer.feature_names)))
    assert [column for column, _ in explainer.groups] == predictors[name].feature_columns


def test_impacts_add_up_to_the_models_score(name, predictors, datasets):
    """SHAP's promise: average score + all impacts = the model's score for that customer.

    This also proves that summing the one-hot columns back together (Contract_* -> Contract)
    loses nothing.
    """
    predictor = predictors[name]
    X = datasets[name][1].head(N_CUSTOMERS)  # [1] = X_test

    impacts = predictor.explainer.column_impacts(X)
    base = predictor.explainer.tree_explainer.expected_value  # the average score (log-odds)
    probability = predictor.model.predict_proba(X)[:, 1]
    log_odds = np.log(probability / (1 - probability))  # probability -> the model's raw score

    # atol: XGBoost computes in 32-bit floats, so allow tiny rounding differences.
    np.testing.assert_allclose(base + impacts.sum(axis=1), log_odds, atol=1e-3)


def test_top_reasons_are_the_biggest_impacts_in_order(name, predictors, datasets):
    explainer = predictors[name].explainer
    X = datasets[name][1].head(N_CUSTOMERS)

    all_reasons = explainer.top_reasons(X, k=3)
    impacts = explainer.column_impacts(X)

    assert len(all_reasons) == len(X)  # one list of reasons per customer
    for (row_label, row), reasons in zip(impacts.iterrows(), all_reasons):
        assert len(reasons) == 3
        sizes = [abs(reason["impact"]) for reason in reasons]
        assert sizes == sorted(sizes, reverse=True)  # biggest first
        # No column left out has a bigger impact than the 3rd reason.
        assert row.abs().nlargest(3).min() == pytest.approx(sizes[-1], abs=1e-3)
        for reason in reasons:  # the value shown is the customer's real value
            assert reason["value"] == X.at[row_label, reason["feature"]]
