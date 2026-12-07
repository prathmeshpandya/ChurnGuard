"""Save, load and use a final model. This is the only module the API (Day 6) needs.

A saved "bundle" is a plain dict holding everything needed to make a decision:
    model       the fitted Pipeline (preprocess + XGBoost)
    threshold   the business-cost cut-off from Day 5
    + the dataset name, input columns, settings and test metrics, for reference.
A plain dict (instead of a custom class) keeps old files loadable even if this code changes.
"""

from pathlib import Path

import joblib
import pandas as pd

from churnguard.config import MODELS_DIR
from churnguard.explain import Explainer


def bundle_path(dataset: str) -> Path:
    return MODELS_DIR / f"churnguard_{dataset}.joblib"


def save_bundle(bundle: dict) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = bundle_path(bundle["dataset"])
    joblib.dump(bundle, path)
    return path


def load_bundle(dataset: str) -> dict:
    """Load a saved bundle.

    joblib files are pickles: loading one can run code stored inside it. Only load files you
    created yourself. Also, a file only loads reliably with the same scikit-learn and XGBoost
    versions it was saved with; uv.lock pins those versions.
    """
    path = bundle_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: uv run python scripts/train_final.py")
    return joblib.load(path)


class ChurnPredictor:
    """Load once, then predict churn (with reasons) for any number of customers."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.model = bundle["model"]
        self.threshold = bundle["threshold"]
        self.feature_columns = bundle["feature_columns"]
        self.explainer = Explainer(self.model)

    @classmethod
    def from_saved(cls, dataset: str) -> "ChurnPredictor":
        return cls(load_bundle(dataset))

    def predict(self, customers: pd.DataFrame, n_reasons: int = 3) -> list[dict]:
        """One result dict per customer (row), in the same order as the input."""
        X = customers[self.feature_columns]  # same columns, same order as in training
        probabilities = self.model.predict_proba(X)[:, 1]
        reasons = self.explainer.top_reasons(X, k=n_reasons)
        return [
            {
                "churn_probability": round(float(p), 4),
                "will_churn": bool(p >= self.threshold),
                "threshold": self.threshold,
                "top_reasons": r,
            }
            for p, r in zip(probabilities, reasons)
        ]
