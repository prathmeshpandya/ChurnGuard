"""Day 5: train the final model, pick the business-cost threshold, explain it, save it.

    uv run python scripts/train_final.py      (needs reports/day4_tuned.json from Day 4)

Steps per dataset:
  1. Build XGBoost with the best settings Day 4 found.
  2. Cross-validated predictions on the training set -> choose the cheapest threshold.
  3. Train on the whole training set, score on the test set at 0.5 and at the new threshold.
  4. SHAP: which columns matter most, and why the riskiest test customer was flagged.
  5. Save the model + threshold to models/churnguard_<dataset>.joblib.

Saves:
    models/churnguard_<dataset>.joblib
    reports/day5_final.json
    reports/figures/day5_cost_curve.png
    reports/figures/day5_shap_importance.png
    reports/figures/day5_shap_beeswarm_<dataset>.png
"""

import json

import matplotlib

matplotlib.use("Agg")  # draw charts to files only, without opening windows
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import shap  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

from churnguard.config import (  # noqa: E402
    COST_FALSE_ALARM,
    COST_MISSED_CHURNER,
    CV_FOLDS,
    DATASETS,
    FINAL_MODEL_KIND,
    RANDOM_STATE,
    REPORTS_DIR,
)
from churnguard.data import load_dataset  # noqa: E402
from churnguard.evaluate import evaluate  # noqa: E402
from churnguard.explain import Explainer  # noqa: E402
from churnguard.models import build_model  # noqa: E402
from churnguard.predict import ChurnPredictor, save_bundle  # noqa: E402
from churnguard.threshold import THRESHOLDS, find_best_threshold, total_cost  # noqa: E402

FIGURES_DIR = REPORTS_DIR / "figures"
DAY4_RESULTS = REPORTS_DIR / "day4_tuned.json"


def load_best_params(dataset: str) -> dict:
    """The best XGBoost settings found by Day 4's search, e.g. {"max_depth": 3, ...}."""
    if not DAY4_RESULTS.exists():
        raise FileNotFoundError(f"{DAY4_RESULTS} not found. Run scripts/train_tuned.py first.")
    with open(DAY4_RESULTS, encoding="utf-8") as f:
        return json.load(f)[dataset]["best_params"][FINAL_MODEL_KIND]


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_results = {}
    cost_fig, cost_axes = plt.subplots(1, len(DATASETS), figsize=(6 * len(DATASETS), 4))
    importance_fig, importance_axes = plt.subplots(1, len(DATASETS), figsize=(6 * len(DATASETS), 5))

    for (name, config), cost_ax, importance_ax in zip(DATASETS.items(), cost_axes, importance_axes):
        X_train, X_test, y_train, y_test = load_dataset(name)
        print(f"\n=== {name.upper()} ===")

        # ---- 1. Final model with Day 4's best settings -----------------------------------
        params = load_best_params(name)
        # set_params uses the same "classifier__" prefix as the Day 4 search.
        model = build_model(config, FINAL_MODEL_KIND).set_params(
            **{f"classifier__{key}": value for key, value in params.items()}
        )

        # ---- 2. Choose the threshold on cross-validated predictions ----------------------
        # cross_val_predict: for each of the 5 folds, train on the other 4 and predict this one.
        # Every training customer gets a probability from a model that never saw them, which is
        # what the model will face in real use, so the threshold chosen here is realistic.
        oof_probability = cross_val_predict(
            model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]  # "oof" = out-of-fold
        threshold, costs = find_best_threshold(
            y_train, oof_probability, COST_MISSED_CHURNER, COST_FALSE_ALARM
        )
        print(f"Cheapest threshold (missed churner = {COST_MISSED_CHURNER:g}x a false alarm): "
              f"{threshold:.2f}")

        cost_ax.plot(THRESHOLDS, costs)
        cost_ax.axvline(threshold, color="red", linestyle="--", label=f"chosen {threshold:.2f}")
        cost_ax.axvline(0.5, color="gray", linestyle=":", label="default 0.50")
        cost_ax.set(title=name, xlabel="threshold", ylabel="total cost (training CV)")
        cost_ax.legend()

        # ---- 3. Train on all training data, score on the test set -----------------------
        model.fit(X_train, y_train)
        test_probability = model.predict_proba(X_test)[:, 1]
        results = {"threshold": threshold, "best_params": params, "test": {}}
        print(f"   {'threshold':<11}{'precision':>10}{'recall':>8}{'f1':>7}{'roc_auc':>9}"
              f"{'cost':>8}")
        for label, t in (("default_0.5", 0.5), ("cost_based", threshold)):
            metrics = evaluate(model, X_test, y_test, threshold=t)
            metrics["cost"] = total_cost(
                y_test, test_probability, t, COST_MISSED_CHURNER, COST_FALSE_ALARM
            )
            results["test"][label] = metrics
            print(f"   {t:<11.2f}{metrics['precision']:>10.3f}{metrics['recall']:>8.3f}"
                  f"{metrics['f1']:>7.3f}{metrics['roc_auc']:>9.3f}{metrics['cost']:>8.0f}")

        # ---- 4. SHAP explanations on the test set ---------------------------------------
        explainer = Explainer(model)
        impacts = explainer.column_impacts(X_test)
        # Global importance = average size of a column's impact, ignoring direction.
        importance = impacts.abs().mean().sort_values()
        results["shap_importance"] = importance.sort_values(ascending=False).round(4).to_dict()
        importance_ax.barh(importance.index, importance.values, color="#4C72B0")
        importance_ax.set(title=name, xlabel="mean |SHAP impact| (test set)")

        # Beeswarm: one dot per customer per column. Red = high value of that column,
        # right of 0 = pushed toward churn. Shows direction, which the bar chart can't.
        explanation = shap.Explanation(
            values=explainer.shap_values(X_test),
            data=explainer.preprocess.transform(X_test),
            feature_names=explainer.feature_names,
        )
        plt.figure()
        shap.plots.beeswarm(explanation, max_display=12, show=False)
        plt.title(f"{name}: SHAP impact per customer (test set)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"day5_shap_beeswarm_{name}.png", dpi=120)
        plt.close("all")

        # ---- 5. Save, then check the saved file works end to end ------------------------
        bundle = {
            "dataset": name,
            "model": model,
            "threshold": threshold,
            "feature_columns": config.feature_columns,
            "best_params": params,
            "costs": {"missed_churner": COST_MISSED_CHURNER, "false_alarm": COST_FALSE_ALARM},
            "test_metrics": results["test"]["cost_based"],
        }
        path = save_bundle(bundle)
        print(f"Saved {path.name}")

        predictor = ChurnPredictor.from_saved(name)
        # argmax = row position of the highest probability; [[...]] keeps it a 1-row DataFrame.
        riskiest = X_test.iloc[[test_probability.argmax()]]
        example = predictor.predict(riskiest)[0]
        results["example_prediction"] = example
        print(f"Riskiest test customer: probability {example['churn_probability']:.3f}, reasons:")
        for reason in example["top_reasons"]:
            print(f"   {reason['feature']:<16} = {reason['value']!s:<18} impact {reason['impact']:+.3f}")

        all_results[name] = results

    cost_fig.tight_layout()
    cost_fig.savefig(FIGURES_DIR / "day5_cost_curve.png", dpi=120)
    importance_fig.tight_layout()
    importance_fig.savefig(FIGURES_DIR / "day5_shap_importance.png", dpi=120)

    with open(REPORTS_DIR / "day5_final.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=lambda value: value.item())
    print(f"\nSaved models to models/ and reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
