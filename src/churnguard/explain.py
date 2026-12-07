"""Explain predictions with SHAP: which columns pushed a customer's churn risk up or down.

SHAP gives every input column a number per customer (its "impact"):
    model output = average output + impact(column 1) + impact(column 2) + ...
  positive impact = pushed the customer TOWARD churning, negative = away from it.
For XGBoost the impacts are in log-odds (the model's internal score before it becomes a
probability), so compare them with each other rather than reading them as percentages.

One-hot encoding turned "Contract" into 3 columns (Contract_Month-to-month, ...). Impacts add
up, so we sum those 3 back into one "Contract" impact, which is what a person wants to read.
"""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def _column_groups(model: Pipeline) -> list[tuple[str, list[int]]]:
    """For each ORIGINAL column, the positions of its columns after preprocessing.

    e.g. [("tenure", [0]), ..., ("Contract", [12, 13, 14]), ...]
    """
    preprocess = model.named_steps["preprocess"]
    groups, position = [], 0
    # transformers_ = the FITTED (name, pipeline, columns) list, in output order (see features.py).
    for name, transformer, columns in preprocess.transformers_:
        if name == "num":  # numeric columns stay one column each
            for column in columns:
                groups.append((column, [position]))
                position += 1
        elif name == "cat":  # one new column per category seen in training
            onehot = transformer.named_steps["onehot"]
            for column, categories in zip(columns, onehot.categories_):
                groups.append((column, list(range(position, position + len(categories)))))
                position += len(categories)
    return groups


def _plain(value):
    """numpy numbers (np.int64, np.float64) -> plain Python, so the API can send them as JSON."""
    return value.item() if isinstance(value, np.generic) else value


class Explainer:
    """Wraps a fitted Pipeline (preprocess + tree classifier) and explains its predictions."""

    def __init__(self, model: Pipeline):
        self.preprocess = model.named_steps["preprocess"]
        # TreeExplainer computes exact SHAP values for tree models (XGBoost, random forest)
        # by walking the trees, so it is fast and needs no sample "background" data.
        self.tree_explainer = shap.TreeExplainer(model.named_steps["classifier"])
        self.groups = _column_groups(model)
        self.feature_names = [  # "cat__Contract_Two year" -> "Contract_Two year"
            name.split("__", 1)[1] for name in self.preprocess.get_feature_names_out()
        ]

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Impact of every PREPROCESSED column: shape (customers, preprocessed columns)."""
        return self.tree_explainer.shap_values(self.preprocess.transform(X))

    def column_impacts(self, X: pd.DataFrame) -> pd.DataFrame:
        """Impact of every ORIGINAL column: one row per customer, one column per input column."""
        values = self.shap_values(X)
        return pd.DataFrame(
            {column: values[:, positions].sum(axis=1) for column, positions in self.groups},
            index=X.index,
        )

    def top_reasons(self, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
        """For each customer, the k columns with the biggest impact (up or down)."""
        impacts = self.column_impacts(X)
        all_reasons = []
        for row_label, row in impacts.iterrows():
            biggest = row.abs().sort_values(ascending=False).index[:k]
            all_reasons.append([
                {
                    "feature": column,
                    "value": _plain(X.at[row_label, column]),  # the customer's actual value
                    "impact": round(float(row[column]), 3),
                }
                for column in biggest
            ])
        return all_reasons
