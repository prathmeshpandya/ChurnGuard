"""Day 4: compare tree models with cross-validation, tune them, then score once on the test set.

    uv run python scripts/train_tuned.py

Steps per dataset:
  1. Cross-validate every model with default settings (training set only).
  2. Tune random forest and XGBoost with RandomizedSearchCV (training set only).
  3. Score the best Day 3 model and the two tuned models on the test set, once.

Saves:
    reports/day4_tuned.json                    CV scores, best settings, test metrics
    reports/figures/day4_cv_comparison.png     CV ROC-AUC per model, both datasets
"""

import json

import matplotlib

matplotlib.use("Agg")  # draw charts to files only, without opening windows
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)

from churnguard.config import CV_FOLDS, DATASETS, PROJECT_ROOT, RANDOM_STATE  # noqa: E402
from churnguard.data import load_dataset  # noqa: E402
from churnguard.evaluate import evaluate  # noqa: E402
from churnguard.models import PARAM_DISTRIBUTIONS, TREE_KINDS, build_model  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Models compared in step 1 (dummy is skipped: we already know it scores 0.5).
CV_KINDS = ("logreg", "logreg_balanced") + TREE_KINDS
N_SEARCH_ITER = 25  # random setting combinations tried per tree model
SCORING = "roc_auc"  # rank quality; independent of the 0.5 threshold, which Day 5 tunes


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Stratified K-fold: cut the training set into 5 parts with the same churn % in each.
    # Each model trains on 4 parts and is scored on the 5th, 5 times, so every training
    # customer is used for scoring exactly once. shuffle + random_state = same parts every run.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    all_results = {}
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6 * len(DATASETS), 4))

    for (name, config), ax in zip(DATASETS.items(), axes):
        X_train, X_test, y_train, y_test = load_dataset(name)
        results = {"cv_roc_auc": {}, "best_params": {}, "test": {}}
        print(f"\n=== {name.upper()} ===")

        # ---- Step 1: cross-validate default models -------------------------------------
        print(f"1) {CV_FOLDS}-fold CV ROC-AUC on the training set (default settings)")
        for kind in CV_KINDS:
            # n_jobs=-1: run the 5 folds in parallel on all CPU cores.
            scores = cross_val_score(
                build_model(config, kind), X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1
            )
            # mean = typical score; std = how much it moves between folds (smaller = more stable)
            results["cv_roc_auc"][kind] = {"mean": scores.mean(), "std": scores.std()}
            print(f"   {kind:<22}{scores.mean():.3f} +/- {scores.std():.3f}")

        # ---- Step 2: tune the tree models ------------------------------------------------
        print(f"2) RandomizedSearchCV ({N_SEARCH_ITER} combinations x {CV_FOLDS} folds each)")
        tuned_models = {}
        for kind in TREE_KINDS:
            search = RandomizedSearchCV(
                build_model(config, kind),
                param_distributions=PARAM_DISTRIBUTIONS[kind],
                n_iter=N_SEARCH_ITER,
                scoring=SCORING,
                cv=cv,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                # refit=True (default): after the search, retrain the best settings on the
                # WHOLE training set, so search.best_estimator_ is ready to use.
            )
            search.fit(X_train, y_train)
            tuned_models[kind] = search.best_estimator_

            # Strip the "classifier__" prefix and round decimals so the settings are easy to read.
            # np.float64 counts as a float, so isinstance catches numpy decimals; float() makes them plain.
            best = {
                k.removeprefix("classifier__"): float(round(v, 4)) if isinstance(v, float) else v
                for k, v in search.best_params_.items()
            }
            results["best_params"][kind] = best
            results["cv_roc_auc"][f"{kind}_tuned"] = {
                "mean": search.best_score_,
                # std of the winning combination's 5 fold scores
                "std": search.cv_results_["std_test_score"][search.best_index_],
            }
            print(f"   {kind + '_tuned':<22}{search.best_score_:.3f}   best: {best}")

        # ---- Step 3: score on the test set, once ----------------------------------------
        # The test set has not been touched by any choice above. Scoring it only now gives an
        # honest estimate of how the chosen models will do on new customers.
        print("3) Test set (threshold 0.5)")
        print(f"   {'model':<22}{'precision':>10}{'recall':>8}{'f1':>7}{'roc_auc':>9}")
        final_models = {"logreg_balanced": build_model(config, "logreg_balanced")}
        final_models["logreg_balanced"].fit(X_train, y_train)
        final_models.update({f"{k}_tuned": m for k, m in tuned_models.items()})

        for label, model in final_models.items():
            metrics = evaluate(model, X_test, y_test)
            results["test"][label] = metrics
            print(
                f"   {label:<22}{metrics['precision']:>10.3f}{metrics['recall']:>8.3f}"
                f"{metrics['f1']:>7.3f}{metrics['roc_auc']:>9.3f}"
            )

        all_results[name] = results

        # Bar chart of CV ROC-AUC; the black line on each bar is ± std across folds.
        labels = list(results["cv_roc_auc"])
        means = [results["cv_roc_auc"][k]["mean"] for k in labels]
        stds = [results["cv_roc_auc"][k]["std"] for k in labels]
        ax.barh(labels, means, xerr=stds, color="#4C72B0", capsize=3)
        ax.set_xlim(0.7, 0.9)
        ax.set_xlabel(f"{CV_FOLDS}-fold CV ROC-AUC (training set)")
        ax.set_title(name)
        ax.invert_yaxis()  # first model at the top

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "day4_cv_comparison.png", dpi=120)
    plt.close(fig)

    # json can't write numpy numbers (np.int64, np.float64). default= is called for anything
    # json doesn't know; .item() turns a numpy number into the plain Python int or float.
    with open(REPORTS_DIR / "day4_tuned.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=lambda value: value.item())
    print(f"\nSaved metrics and chart to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
