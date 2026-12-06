"""Build complete models: preprocessor + classifier in one scikit-learn Pipeline.

Why one Pipeline? Calling model.fit(X_train, y_train) then fits the preprocessor AND the
classifier on training data only (no leakage), and model.predict(raw_rows) works on raw
columns directly. That is exactly what the API on Day 6 needs.
"""

from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churnguard.config import RANDOM_STATE, DatasetConfig
from churnguard.features import build_preprocessor

# Day 3 models (straight-line patterns only) and Day 4 models (tree-based, non-linear).
BASELINE_KINDS = ("dummy", "logreg", "logreg_balanced")
TREE_KINDS = ("random_forest", "xgboost")
MODEL_KINDS = BASELINE_KINDS + TREE_KINDS


def _make_classifier(kind: str):
    if kind == "dummy":
        # Always predicts the most common class ("stays"). Learns nothing about customers.
        # Any real model must beat this, or it is useless.
        return DummyClassifier(strategy="most_frequent")
    if kind == "logreg":
        # Logistic regression: learns one weight per input column, adds them up, and squashes
        # the total into a probability between 0 and 1 of churning.
        # max_iter=1000 gives the solver enough steps to finish learning.
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if kind == "logreg_balanced":
        # Same model, but mistakes on churners (the rarer class) count more during training,
        # in proportion to how rare they are. It catches more churners, with more false alarms.
        return LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )
    if kind == "random_forest":
        # Random forest: hundreds of decision trees, each trained on a random sample of
        # customers and a random subset of columns. A new customer's churn probability is the
        # average vote of all trees. Trees can learn rules like "Age > 45 AND NumOfProducts >= 3",
        # which a single weight per column (logistic regression) cannot.
        return RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
    if kind == "xgboost":
        # XGBoost (gradient boosting): trees are built ONE AFTER ANOTHER. Each new small tree
        # focuses on the customers the previous trees got wrong, and learning_rate controls how
        # much each tree is allowed to change the prediction.
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=4,
            eval_metric="logloss",  # what XGBoost minimises while training (log loss)
            tree_method="hist",     # bins numbers into buckets: much faster, same accuracy
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model kind {kind!r}. Choose one of: {MODEL_KINDS}")


def build_model(config: DatasetConfig, kind: str) -> Pipeline:
    """Return an untrained Pipeline: preprocess the columns, then classify."""
    return Pipeline([
        ("preprocess", build_preprocessor(config)),
        ("classifier", _make_classifier(kind)),
    ])


# Search spaces for RandomizedSearchCV (Day 4). Each run picks one random value per setting.
# The "classifier__" prefix means "the n_estimators of the Pipeline step named classifier".
#   randint(a, b)       whole number from a to b-1
#   uniform(a, w)       decimal from a to a+w
#   loguniform(a, b)    decimal from a to b, where small values are as likely as large ones
#                       (good for learning rates: 0.01 to 0.03 matters as much as 0.1 to 0.3)
PARAM_DISTRIBUTIONS: dict[str, dict] = {
    "random_forest": {
        "classifier__n_estimators": randint(200, 601),
        "classifier__max_depth": [None, 5, 8, 12, 16],       # None = grow until leaves are pure
        "classifier__min_samples_leaf": randint(1, 21),      # bigger = smoother, less overfitting
        "classifier__max_features": ["sqrt", 0.3, 0.5],      # columns each split may look at
        "classifier__class_weight": [None, "balanced_subsample"],  # weight churners more?
    },
    "xgboost": {
        "classifier__n_estimators": randint(100, 801),
        "classifier__learning_rate": loguniform(0.01, 0.3),
        "classifier__max_depth": randint(2, 8),
        "classifier__subsample": uniform(0.6, 0.4),          # % of customers per tree: 0.6-1.0
        "classifier__colsample_bytree": uniform(0.6, 0.4),   # % of columns per tree: 0.6-1.0
        "classifier__min_child_weight": randint(1, 11),      # bigger = fewer tiny, noisy splits
        "classifier__scale_pos_weight": [1, 2, 3, 4],        # XGBoost's way to weight churners
    },
}
