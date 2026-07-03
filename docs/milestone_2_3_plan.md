# Milestones 2 & 3 — Implementation Plan

## Goal

Close all remaining gaps from the [gap analysis](file:///C:/Users/novas/.gemini/antigravity/brain/5ab8238d-cf73-42e6-b2dd-e33e7c750f48/gap_analysis.md) for **Milestone 2 (Model Development & Evaluation)** and **Milestone 3 (Advanced Techniques & Cloud Deployment)**. After this work, the project will have:

- **M2**: Feature selection in production, cross-validation, Bayesian optimization (Optuna), threshold tuning, precision-recall curves in the dashboard, and a formal Model Evaluation Report
- **M3**: Ensemble model serving, Docker containerization, Azure deployment scaffolding, Swagger/OpenAPI docs, API authentication, input validation, rate limiting, and a CI/CD pipeline

---

## Current State vs. Target (Gap Summary)

### Milestone 2 — Already Done ✅ (from M1 work)
- Multi-model comparison (XGBoost, Random Forest, ANN) in [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py)
- Hyperparameter tuning (Grid + Random search) in production pipeline
- Champion-challenger model validation before deployment
- SMOTE class imbalance handling with configurable `balance_method`
- `class_weight='balanced'` fallback for Random Forest

### Milestone 2 — Remaining Gaps ❌
| # | Gap | Effort |
|---|---|---|
| 1 | No formal feature selection in production (uses all 95+ features) | Medium |
| 2 | No cross-validation (StratifiedKFold) in server training | Low |
| 3 | No Bayesian optimization (Optuna) | Medium |
| 4 | No threshold tuning for business impact (cost-matrix analysis) | Medium |
| 5 | No Precision-Recall curves in dashboard | Low |
| 6 | No Model Evaluation Report document | Medium |

### Milestone 3 — All Gaps ❌
| # | Gap | Effort |
|---|---|---|
| 7 | No ensemble model serving (Voting/Stacking) in production | Medium |
| 8 | No Docker containerization (Dockerfile, docker-compose) | Medium |
| 9 | No Azure deployment scaffolding (AzureML scripts, IaC) | Medium |
| 10 | No Swagger/OpenAPI documentation | Low |
| 11 | No API authentication (JWT / API keys) | Low |
| 12 | No input validation schemas (Pydantic models) | Low |
| 13 | No rate limiting | Low |
| 14 | No API versioning (`/api/v1/`) | Low |
| 15 | No CI/CD pipeline (GitHub Actions) | Medium |

---

## Proposed Changes

### Component 1: Feature Selection Module (M2)

#### [NEW] [feature_selection.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/feature_selection.py)

A dedicated feature selection module implementing multiple strategies:

- **`select_features_rfe(X, y, n_features=30)`** — Recursive Feature Elimination using a lightweight tree estimator. Reduces 95+ raw features to the top N most informative features.
- **`select_features_importance(X, y, threshold=0.005)`** — XGBoost feature importance-based selection. Drops features below a cumulative importance threshold.
- **`select_features_mutual_info(X, y, n_features=30)`** — Mutual information-based selection via `mutual_info_classif`.
- **`run_feature_selection(X, y, method='importance', n_features=30)`** — Unified dispatcher. Saves selected feature names to `models/selected_features.json`.

#### [MODIFY] [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py)

- After preprocessing, call `feature_selection.run_feature_selection()` to reduce feature space.
- Save selected feature list alongside model artifacts.
- Apply selection consistently during prediction alignment in [predict.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/predict.py).

#### [MODIFY] [predict.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/predict.py)

- Load `selected_features.json` and use only selected features during inference (replacing current `feature_columns.json` logic or adding a fallback).

#### [MODIFY] [config.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/config.py)

- Add `SELECTED_FEATURES_PATH` config constant.
- Add `FEATURE_SELECTION_METHOD` (default `'importance'`).
- Add `FEATURE_SELECTION_N` (default `30`).

---

### Component 2: Cross-Validation in Training (M2)

#### [MODIFY] [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py)

Add StratifiedKFold cross-validation for baseline model evaluation:

- After splitting data, run 3-fold StratifiedGroupKFold CV on the training set for each candidate algorithm.
- Report mean ± std ROC-AUC across folds.
- Use CV results (not single-split results) to select the best baseline algorithm.
- Store CV metrics in `training_info.json` for dashboard display.
- Keep the final refit on the full training set for the deployed model.

---

### Component 3: Bayesian Optimization with Optuna (M2)

#### [MODIFY] [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py)

Add Optuna-based Bayesian hyperparameter optimization as a third `tuning_method` option:

- When `tuning_method='bayesian'`, create an Optuna study with a 2-fold CV objective.
- Define search spaces per algorithm:
  - **XGBoost**: `n_estimators [50,200]`, `max_depth [3,8]`, `learning_rate [0.01,0.3]`, `subsample [0.6,1.0]`, `colsample_bytree [0.6,1.0]`
  - **RandomForest**: `n_estimators [50,200]`, `max_depth [3,10]`, `min_samples_split [2,10]`
  - **ANN**: `hidden_layer_sizes`, `alpha`, `learning_rate_init`
- Run 10 trials (configurable) and use the best trial's parameters.
- Log all Optuna trial results for potential MLflow integration later.

#### [MODIFY] [requirements.txt](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/requirements.txt)

Add `optuna>=3.0`.

#### [MODIFY] [retraining.html](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/templates/retraining.html)

Add "Bayesian (Optuna)" as a tuning method option in the retraining configuration form.

---

### Component 4: Threshold Tuning & Business Metrics (M2)

#### [NEW] [threshold_optimizer.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/threshold_optimizer.py)

Module that analyzes different probability thresholds and their business impact:

- **`optimize_threshold(y_true, y_probs, cost_fn=10, cost_fp=1)`** — Finds optimal threshold minimizing total business cost.
  - `cost_fn` = cost of a missed churn (false negative) — e.g., lost customer revenue
  - `cost_fp` = cost of unnecessary intervention (false positive) — e.g., wasted retention offer
- **`compute_threshold_curve(y_true, y_probs, thresholds)`** — Returns precision, recall, F1, business cost at each threshold.
- **`get_business_metrics(predictions_df, avg_revenue=500)`** — Computes:
  - Revenue at risk (high-risk customers × avg revenue)
  - Estimated save rate (industry benchmark ~25%)
  - Retention ROI estimate

#### [MODIFY] [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py)

- After final model evaluation, call `threshold_optimizer.optimize_threshold()`.
- Save optimal threshold in `training_info.json`.
- Include business cost metrics in the model evaluation output.

#### [MODIFY] [routes.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/api/routes.py)

- Add **`GET /api/threshold-analysis`** endpoint returning the threshold curve data and optimal threshold.
- Extend **`GET /api/dashboard-metrics`** with business metrics (revenue at risk, retention ROI).

---

### Component 5: Precision-Recall Curves in Dashboard (M2)

#### [MODIFY] [routes.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/api/routes.py)

- Extend **`GET /api/model-monitoring`** to include PR curve data points (computed from test set predictions during training and saved alongside metrics).

#### [MODIFY] [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py)

- After evaluation, compute precision-recall curve points using `sklearn.metrics.precision_recall_curve`.
- Save downsampled curve data (50 points) in `training_info.json`.

#### [MODIFY] [performance.html](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/templates/performance.html)

- Add a new chart card: "Precision-Recall Curve" alongside the existing metrics/loss charts.
- Add a "Threshold Analysis" chart showing F1/precision/recall across thresholds.

#### [MODIFY] [performance.js](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/static/js/performance.js)

- Fetch and render the PR curve and threshold analysis using Chart.js.

---

### Component 6: Model Evaluation Report Document (M2)

#### [NEW] [model_evaluation_report.md](file:///c:/projects/Depi_R4/final/churn-pred/docs/model_evaluation_report.md)

Formal deliverable document containing:

- Multi-model comparison results (XGBoost vs. RF vs. ANN baselines)
- Cross-validation performance with confidence intervals
- Hyperparameter tuning results (Grid, Random, Bayesian comparison)
- Feature selection analysis (which features were kept and why)
- Confusion matrix analysis with business interpretation
- ROC-AUC and PR curve analysis
- Threshold optimization results with business cost analysis
- Champion-challenger validation log
- Final model configuration and recommended deployment settings

---

### Component 7: Ensemble Model Serving (M3)

#### [MODIFY] [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py)

Add ensemble model options to the training pipeline:

- **VotingClassifier** — Soft voting ensemble combining XGBoost, Random Forest, and ANN with tuned weights.
- **StackingClassifier** — Two-layer ensemble with base models as level-0 and Logistic Regression as meta-learner.
- When `target_algorithm='Ensemble'` or `target_algorithm='Stacking'`, train the ensemble instead of individual models.
- The ensemble is saved/loaded as a single joblib artifact, transparent to the prediction pipeline.

#### [MODIFY] [retraining.html](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/templates/retraining.html)

- Enable the algorithm dropdown to include `Voting Ensemble` and `Stacking Ensemble` options (remove "Coming Soon" disabled state from existing options, add new ensemble entries).

---

### Component 8: Docker Containerization (M3)

#### [NEW] [Dockerfile](file:///c:/projects/Depi_R4/final/churn-pred/Dockerfile)

Multi-stage Dockerfile:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY churn-pred-server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY churn-pred-server/ .
COPY data/ /app/data/
EXPOSE 5000
CMD ["python", "app.py"]
```

#### [NEW] [docker-compose.yml](file:///c:/projects/Depi_R4/final/churn-pred/docker-compose.yml)

```yaml
services:
  churnguard:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - ./data:/app/data
      - model_store:/app/models
    environment:
      - DEBUG=false
volumes:
  model_store:
```

#### [NEW] [.dockerignore](file:///c:/projects/Depi_R4/final/churn-pred/.dockerignore)

Exclude `.git`, `__pycache__`, `.pytest_cache`, notebook files, etc.

---

### Component 9: Azure Deployment Scaffolding (M3)

#### [NEW] [azure/](file:///c:/projects/Depi_R4/final/churn-pred/azure/) directory

Scaffolding for Azure Machine Learning deployment:

- **`azure/deploy_config.yml`** — Azure ML deployment configuration (compute target, instance type, scale settings)
- **`azure/register_model.py`** — Script to register the trained model in Azure ML workspace
- **`azure/deploy_endpoint.py`** — Script to deploy as a managed online endpoint
- **`azure/score.py`** — Azure ML scoring script (entry point for the deployed endpoint)
- **`azure/environment.yml`** — Conda environment specification for Azure ML
- **`azure/README.md`** — Step-by-step Azure deployment instructions

> [!NOTE]
> These are functional scaffolding scripts. Full Azure deployment requires an active Azure subscription and ML workspace. The scripts are ready to execute once Azure credentials are configured.

---

### Component 10: Swagger/OpenAPI Documentation (M3)

FastAPI already has built-in OpenAPI support. We need to enhance it:

#### [MODIFY] [app.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/app.py)

- Add OpenAPI metadata (title, description, version, contact info, tags).
- Swagger UI is already at `/docs` by default in FastAPI.

#### [MODIFY] [routes.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/api/routes.py)

- Add proper docstrings, response models, and OpenAPI tags to all API endpoints.
- Group endpoints by tags: "Dashboard", "Predictions", "Model Management", "Data Quality", "EDA".

#### [NEW] [api/schemas.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/api/schemas.py)

Pydantic response/request models for all endpoints:

- `PredictionRequest` — Single customer prediction input
- `BatchPredictionResponse` — Batch prediction results
- `DashboardMetricsResponse` — Dashboard KPI structure
- `RetrainingRequest` — Retraining configuration input
- `ModelMonitoringResponse` — Performance metrics structure
- `ThresholdAnalysisResponse` — Threshold curve data

---

### Component 11: API Authentication & Security (M3)

#### [NEW] [api/auth.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/api/auth.py)

Implement API key authentication:

- **API Key middleware** — Check `X-API-Key` header on protected endpoints.
- Store valid API keys in config (with support for environment variables).
- Web UI routes (`/`, `/customers`, `/eda`, etc.) remain unauthenticated for browser access.
- API endpoints (`/api/*`) require API key authentication.
- Include a "demo" key in config for development.

#### [MODIFY] [config.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/config.py)

- Add `API_KEYS` list and `API_AUTH_ENABLED` toggle.

#### [MODIFY] [routes.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/api/routes.py)

- Apply `Depends(verify_api_key)` to API endpoints.

---

### Component 12: Rate Limiting (M3)

#### [MODIFY] [app.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/app.py)

- Add `slowapi` rate limiter middleware.
- Default limit: 60 requests/minute per IP for API endpoints.
- Higher limit for dashboard/UI routes.

#### [MODIFY] [requirements.txt](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/requirements.txt)

Add `slowapi>=0.1.9`.

---

### Component 13: CI/CD Pipeline (M3)

#### [NEW] [.github/workflows/ci.yml](file:///c:/projects/Depi_R4/final/churn-pred/.github/workflows/ci.yml)

GitHub Actions workflow:

- **Trigger**: On push to `main` and pull requests
- **Jobs**:
  1. **Lint** — Run `flake8` for code quality
  2. **Test** — Run `pytest tests/ -v` with a minimal dataset
  3. **Docker Build** — Build the Docker image to validate Dockerfile
  4. **Deploy** (manual trigger) — Push to Azure Container Registry and deploy

---

## Summary of All Files Changed

| Action | File | Component | Milestone |
|---|---|---|---|
| NEW | `ml/feature_selection.py` | Feature Selection | M2 |
| NEW | `ml/threshold_optimizer.py` | Threshold Tuning | M2 |
| NEW | `docs/model_evaluation_report.md` | Evaluation Report | M2 |
| NEW | `api/schemas.py` | Input Validation / OpenAPI | M3 |
| NEW | `api/auth.py` | API Authentication | M3 |
| NEW | `Dockerfile` | Containerization | M3 |
| NEW | `docker-compose.yml` | Containerization | M3 |
| NEW | `.dockerignore` | Containerization | M3 |
| NEW | `azure/` directory (6 files) | Azure Deployment | M3 |
| NEW | `.github/workflows/ci.yml` | CI/CD Pipeline | M3 |
| MODIFY | `ml/train.py` | Feature selection, CV, Optuna, ensembles, PR curves, threshold | M2+M3 |
| MODIFY | `ml/predict.py` | Feature selection integration | M2 |
| MODIFY | `config.py` | New constants (features, auth, rate limit) | M2+M3 |
| MODIFY | `requirements.txt` | Add optuna, slowapi | M2+M3 |
| MODIFY | `api/routes.py` | Threshold API, PR data, auth, OpenAPI tags, schemas | M2+M3 |
| MODIFY | `app.py` | OpenAPI metadata, rate limiting | M3 |
| MODIFY | `templates/performance.html` | PR curve chart, threshold chart | M2 |
| MODIFY | `static/js/performance.js` | PR curve & threshold rendering | M2 |
| MODIFY | `templates/retraining.html` | Ensemble + Bayesian options | M2+M3 |
| MODIFY | `templates/dashboard.html` | Business metrics (revenue at risk) | M2 |
| MODIFY | `static/js/dashboard.js` | Render business metrics | M2 |

---

## Open Questions

> [!IMPORTANT]
> **Azure Subscription**: Do you have an active Azure subscription and Azure ML workspace for real deployment, or should I create the deployment scripts as ready-to-run scaffolding only?

> [!IMPORTANT]
> **Feature Selection Aggressiveness**: The current model uses ~95 features. Should we target reducing to ~30 features (recommended for interpretability and speed), or a different number?

> [!IMPORTANT]
> **API Authentication Scope**: Should API authentication be enabled by default (`API_AUTH_ENABLED=True`), or should it default to disabled for easier development and be toggled on for production?

---

## Verification Plan

### Automated Tests

```bash
cd churn-pred-server && python -m pytest tests/ -v
```

New tests to add in [test_pipeline.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/tests/test_pipeline.py):

- `test_feature_selection()` — Verify feature reduction produces a smaller feature set
- `test_cross_validation()` — Verify CV produces mean/std metrics
- `test_bayesian_optimization()` — Verify Optuna study completes without error
- `test_threshold_optimization()` — Verify optimal threshold is found within valid range
- `test_ensemble_training()` — Verify VotingClassifier/StackingClassifier trains and predicts
- `test_api_authentication()` — Verify protected endpoints reject unauthenticated requests
- `test_pydantic_schemas()` — Verify request/response schemas validate correctly
- `test_docker_build()` — Validate Dockerfile builds successfully (CI only)

### Manual Verification

- Start server and verify:
  - `/docs` shows Swagger UI with all endpoints documented
  - `/api/threshold-analysis` returns threshold curve data
  - `/performance` page displays PR curve and threshold chart
  - `/retraining` page shows Bayesian and Ensemble options
  - `/api/dashboard-metrics` includes `revenueAtRisk` and `retentionROI` fields
  - Retraining with `algorithm=Ensemble` succeeds
  - API key authentication blocks unauthorized requests when enabled
  - `docker-compose up` builds and runs the application successfully
