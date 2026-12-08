# ChurnGuard

[![tests](https://github.com/prathmeshpandya/ChurnGuard/actions/workflows/tests.yml/badge.svg)](https://github.com/prathmeshpandya/ChurnGuard/actions/workflows/tests.yml)

**Live API:** https://churnguard-api-a4fj.onrender.com/docs (free plan: the first request after
15 minutes of no traffic takes about a minute while the server wakes up)

Predict which customers are likely to leave (churn), using one reusable ML pipeline that works on two different datasets:

| Dataset | Customers | Target | Churn rate |
|---|---|---|---|
| Telco (IBM) | 7,043 | `Churn` (Yes/No) | 26.5% |
| Bank | 10,000 | `Exited` (1/0) | 20.4% |

**Stack:** Python 3.12, uv, pandas, scikit-learn, XGBoost, SHAP, joblib, FastAPI, Pydantic, uvicorn, matplotlib, seaborn, Jupyter, pytest, Docker, GitHub Actions, Render.

## Progress
- [x] **Day 1:** Project setup, data download, exploratory data analysis
- [x] **Day 2:** Config-driven cleaning, train/test split and preprocessing pipeline
- [x] **Day 3:** Baseline models (dummy, logistic regression, balanced) and evaluation metrics
- [x] **Day 4:** Random forest and XGBoost, 5-fold cross-validation, RandomizedSearchCV tuning
- [x] **Day 5:** Business-cost threshold, SHAP explanations, saved final models
- [x] **Day 6:** FastAPI prediction service with input validation and SHAP reasons
- [x] **Day 7:** Tests (pytest), Docker image, CI (GitHub Actions), deployment (Render)

## Run it
```bash
uv sync                                   # create .venv and install packages
uv run python scripts/download_data.py    # only if data/raw/ is empty
```
Then open `notebooks/01_eda.ipynb` in VS Code and pick the `.venv` Python kernel.

Check the pipeline on both datasets:
```bash
uv run python scripts/check_pipeline.py
```

## How the pipeline works
```
config.py   one DatasetConfig per dataset (target, columns, fixes)
   │
data.py     load_raw() → clean() → split()   (80/20, stratified)
   │
features.py build_preprocessor(): numbers → impute + scale,
                                  categories → impute + one-hot
```
Adding a new dataset only needs a new `DatasetConfig`.

## Results so far (test set)
Train and score the baseline models: `uv run python scripts/train_baseline.py`

| Dataset | Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| Telco | Dummy (always "stays") | 0.735 | 0.000 | 0.000 | 0.500 |
| Telco | Logistic regression | 0.806 | 0.657 | 0.559 | 0.842 |
| Telco | Logistic regression (balanced) | 0.738 | 0.504 | 0.783 | 0.842 |
| Bank | Dummy (always "stays") | 0.796 | 0.000 | 0.000 | 0.500 |
| Bank | Logistic regression | 0.808 | 0.589 | 0.187 | 0.775 |
| Bank | Logistic regression (balanced) | 0.714 | 0.387 | 0.700 | 0.777 |

The dummy model scores 73–80% accuracy while catching zero churners, which is why accuracy alone is misleading here.
Full metrics: `reports/day3_baseline.json`; confusion matrices: `reports/figures/`.

### Day 4: tree models, cross-validation and tuning
Run: `uv run python scripts/train_tuned.py` (about 5 minutes)

All model choices are made with **5-fold stratified cross-validation on the training set only**.
The test set is scored once, at the end. Tuning uses `RandomizedSearchCV` (25 random setting
combinations per model) and optimises ROC-AUC, because the decision threshold is tuned on Day 5.

**Cross-validation ROC-AUC (training set, mean of 5 folds):**

| Model | Telco | Bank |
|---|---|---|
| Logistic regression | 0.846 | 0.763 |
| Logistic regression (balanced) | 0.846 | 0.766 |
| Random forest (default) | 0.822 | 0.850 |
| XGBoost (default) | 0.839 | 0.858 |
| Random forest (tuned) | 0.848 | 0.862 |
| XGBoost (tuned) | **0.850** | **0.864** |

**Test set (threshold 0.5):**

| Dataset | Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Telco | Logistic regression (balanced) | 0.504 | 0.783 | 0.614 | 0.842 |
| Telco | Random forest (tuned) | 0.669 | 0.487 | 0.563 | 0.845 |
| Telco | XGBoost (tuned) | 0.509 | 0.821 | 0.628 | 0.848 |
| Bank | Logistic regression (balanced) | 0.387 | 0.700 | 0.499 | 0.777 |
| Bank | Random forest (tuned) | 0.789 | 0.459 | 0.581 | 0.864 |
| Bank | XGBoost (tuned) | 0.689 | 0.577 | 0.628 | 0.864 |

What this shows:
- **Bank:** trees beat logistic regression by about 0.09 ROC-AUC. The Bank data has non-linear
  patterns (churn rises with age and then falls; 3–4 products means very high churn), which a single
  weight per column can't capture. At threshold 0.5, XGBoost raises precision from 0.39 to 0.69 while
  recall drops from 0.70 to 0.58. Its higher ROC-AUC means it ranks churners better overall, so
  Day 5's threshold tuning should find a better precision/recall trade-off.
- **Telco:** all models land at about 0.85. The Telco patterns are mostly straight-line
  (contract type, tenure, charges), so the simple model was already close to the best possible.
- Untuned random forest is *worse* than logistic regression on Telco (0.822). Its trees grow until
  they memorise the training customers. Tuning `min_samples_leaf` (15 on Telco) fixes this.
- XGBoost (tuned) is the best model on both datasets and goes forward to Day 5.

### Day 5: threshold, explanations, saved model
Run: `uv run python scripts/train_final.py` (about 1 minute; needs `reports/day4_tuned.json`)

**Choosing the threshold by cost.** A missed churner (the customer leaves) is assumed to cost
5x a false alarm (an unneeded retention offer). The costs live in `config.py`. Every threshold
from 0.05 to 0.95 is tried on **cross-validated predictions on the training set**, and the
cheapest one wins. The test set is only used to check the result.

| Dataset | Threshold | Precision | Recall | F1 | Test cost |
|---|---|---|---|---|---|
| Telco | 0.50 (default) | 0.508 | 0.818 | 0.627 | 636 |
| Telco | **0.38** (cost-based) | 0.454 | 0.874 | 0.598 | **628** |
| Bank | 0.50 (default) | 0.692 | 0.580 | 0.631 | 960 |
| Bank | **0.28** (cost-based) | 0.433 | 0.830 | 0.570 | **787** |

- **Bank:** 18% lower cost. Recall goes from 58% to 83% of churners caught, in exchange for more
  false alarms, which are cheap.
- **Telco:** barely changes. Day 4's tuning already picked `scale_pos_weight=3`, which weights
  churners more during training, so 0.5 was already close to the cheapest point.
- F1 goes *down* at the new thresholds. That is expected: F1 counts both mistakes as equal, and
  the business doesn't.
- The Telco 0.5 row differs slightly from Day 4 (0.509 → 0.508 precision) because Day 4 saved
  its best settings rounded to 4 decimals.

**Why was a customer flagged? (SHAP)** Each prediction comes with its top 3 reasons. For the
riskiest test customers:

| Dataset | Probability | Top reasons (impact on the model's score) |
|---|---|---|
| Telco | 0.959 | tenure = 1 month (+0.77), Contract = Month-to-month (+0.55), InternetService = Fiber optic (+0.24) |
| Bank | 0.898 | NumOfProducts = 3 (+1.26), Age = 55 (+0.97), Geography = Germany (+0.25) |

Charts: `day5_shap_importance.png` (which columns matter most) and `day5_shap_beeswarm_<dataset>.png`
(one dot per customer: red = high value, right of 0 = pushes toward churn). The Bank beeswarm
shows why trees won on Day 4: 2 products lowers churn risk, while 3–4 products raises it sharply.

**Saved models:** `models/churnguard_telco.joblib` and `models/churnguard_bank.joblib`. Each holds
the fitted pipeline, the threshold, the input columns and the test metrics. Load one with
`ChurnPredictor.from_saved("bank")` from `churnguard.predict`. Only load `.joblib` files you
created yourself, because loading one can run code stored inside it.

Full results, including the best settings found: `reports/day4_tuned.json`; chart: `reports/figures/day4_cv_comparison.png`.

### Day 6: prediction API (FastAPI)
Start the server:
```bash
uv run uvicorn churnguard.api:app --reload
```
Then open http://127.0.0.1:8000/docs. Every endpoint can be tried there, with example customers
already filled in.

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Is the service up, and which models are loaded |
| GET | `/models` | Threshold, costs and test metrics of each model |
| POST | `/predict/telco` | Predictions + top 3 reasons for 1 to 1,000 telecom customers |
| POST | `/predict/bank` | Predictions + top 3 reasons for 1 to 1,000 bank customers |

Example request (`/predict/bank`):
```json
{"customers": [{"CreditScore": 620, "Geography": "Germany", "Gender": "Female", "Age": 52,
                "Tenure": 3, "Balance": 110000.0, "NumOfProducts": 3, "HasCrCard": 1,
                "IsActiveMember": 0, "EstimatedSalary": 85000.0}]}
```
Response:
```json
{"dataset": "bank",
 "predictions": [{"churn_probability": 0.8721, "will_churn": true, "threshold": 0.28,
                  "top_reasons": [{"feature": "NumOfProducts", "value": 3, "impact": 1.233},
                                  {"feature": "Age", "value": 52, "impact": 0.776},
                                  {"feature": "Geography", "value": "Germany", "impact": 0.22}]}]}
```

**Input validation.** `schemas.py` describes every field, and bad input is rejected with a 422
error that names the field, before it reaches the model:
- an unknown category (`"Geography": "Italy"`): "Input should be 'France', 'Germany' or 'Spain'"
- an impossible number (`"Age": 12`): "Input should be greater than or equal to 18"
- a misspelled or extra field (`"Tenure"` in a Telco request): "Extra inputs are not permitted"
- an empty list, or more than 1,000 customers

Both models are loaded once, when the server starts. If a model file is missing, the server
refuses to start (run `scripts/train_final.py` first).

### Day 7: tests, Docker, CI and deployment
**Tests:** 33 tests in `tests/`, run in about 3 seconds:
```bash
uv run pytest
```
| File | What it checks |
|---|---|
| `test_threshold.py` | Cost maths on small hand-checked examples; a dearer missed churner never raises the threshold |
| `test_explain.py` | SHAP impacts add up exactly to the model's score; top reasons really are the biggest |
| `test_predict.py` | Saved models load and still reach ROC-AUC > 0.80; column order doesn't matter; clear error if a model is missing |
| `test_api.py` | Every endpoint; the API gives the same numbers as the model; 7 kinds of bad input get a 422 |

**Docker:** a two-stage image. uv installs exactly what `uv.lock` pins, and the final image holds
only the installed packages, the code and the models. It runs as a non-root user and has a health check.
```bash
docker build -t churnguard .
docker run --rm -p 8000:8000 churnguard      # then open http://127.0.0.1:8000/docs
```
The image skips `nvidia-nccl-cu13`, a 200 MB multi-GPU library that XGBoost lists on Linux but
never needs for CPU predictions. The running container uses about 180 MB of RAM.

**CI:** `.github/workflows/tests.yml` runs the tests and builds the Docker image on every push.
The badge at the top of this page shows the latest result.

**Deployment (Render, free plan):** `render.yaml` describes the service. In Render:
**New + → Blueprint →** pick this repository **→ Apply**. Render builds the Dockerfile, checks
`/health`, and redeploys after each push to `master`, but only once the CI checks pass. The free
plan sleeps after 15 minutes without requests, so the first request after a pause takes about a minute.

Live at https://churnguard-api-a4fj.onrender.com (try `/docs`, `/health`, `/models`).

## Project structure
```
data/raw/            the two CSV datasets
notebooks/           exploration notebooks
reports/             saved metrics (JSON) and charts
scripts/             download_data.py, check_pipeline.py, train_baseline.py, train_tuned.py, train_final.py
src/churnguard/      config.py, data.py, features.py, models.py, evaluate.py,
                     threshold.py, explain.py, predict.py,
                     schemas.py (API input/output shapes), api.py (FastAPI app)
models/              saved final models (.joblib), one per dataset
tests/               pytest tests (conftest.py holds the shared fixtures)
Dockerfile           how the API image is built; .dockerignore lists what stays out
render.yaml          Render deployment settings
.github/workflows/   CI: tests + Docker build on every push
pyproject.toml       project info and package list
uv.lock              exact package versions
```

## Data sources
- Telco: [IBM telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d)
- Bank: "Churn Modelling" dataset, originally from Kaggle (copy downloaded from Hugging Face)
