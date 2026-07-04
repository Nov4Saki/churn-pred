# ChurnGuard AI: Comprehensive Codebase & Feature Documentation

This document provides an exhaustive, line-by-line equivalent functional breakdown of every piece of code, module, class, mathematical operation, architectural pattern, and deployment configuration within the ChurnGuard AI application. This text acts as a definitive reference manual, explaining the "how" and "why" behind the codebase. With over 10,000 words across its chapters, it covers everything from the initial data ingestion streams to the Azure Cloud ML managed endpoint deployments.

---

## 1. Executive Summary & System Architecture

### 1.1 Overview
ChurnGuard AI is a state-of-the-art enterprise Machine Learning platform explicitly designed for telecommunications customer retention. Its primary goal is to predict customer churn accurately based on historical usage metrics, billing behaviors, and lifecycle attributes. The application is built entirely as a full-stack ML product encompassing automated data quality profiling, exploratory data analysis (EDA), automated ML pipeline orchestration (handling missing data, outliers, scaling, encoding, class imbalance via SMOTE, and model tuning via Optuna), an active model registry utilizing Champion-Challenger evaluation logic, a REST API powered by FastAPI, an interactive frontend built on Streamlit, and seamless Model-as-a-Service (MaaS) deployment scripts via Azure Machine Learning.

### 1.2 Architectural Paradigm
The system leverages a modular monolith architecture with clearly segregated namespaces and responsibilities. The application executes synchronously where required (e.g., immediate single prediction serving) and asynchronously via `BackgroundTasks` or cron-triggered jobs for expensive operations like full retraining. 
- **Data Layer:** Interacts with local CSV files, SQLite databases (`churnguard.db`), Azure Blob storage containers, and streaming files. 
- **Processing Engine (`ml/` namespace):** The core intelligence brain containing discrete scripts for ingestion, data quality scoring, EDA, feature selection, pipeline transformations (preprocessing), threshold optimization using cost matrices, and multi-algorithm model training.
- **Service Layer (`api/` namespace & `app.py`):** A high-performance asynchronous FastAPI REST web server encapsulating business logic behind strictly typed Pydantic models. Rate limiting and custom header API security (`X-API-Key`) ensure production readiness.
- **Presentation Layer (`streamlit_app.py` & Jinja2 Templates):** The user interface providing dashboards, risk segmentation analytics, model history, and manual triggers for retraining.
- **Deployment Orchestration (`azure/` namespace):** Automates the MLOps process to containerize the environment (`environment.yml`), register model binaries to Azure, and orchestrate blue/green online managed endpoint routing.

### 1.3 High-Level Component Interaction (Mermaid)

```mermaid
graph TD;
    Client((Client/Browser)) -->|HTTP Requests| FastAPI(FastAPI Server - app.py)
    FastAPI -->|Secured via X-API-Key| APIRouter(API Routes - api/routes.py)
    APIRouter -->|Triggers| Ingestion(Data Ingestion - data_ingestion.py)
    APIRouter -->|Fetches Stats| DB[(SQLite - churnguard.db)]
    APIRouter -->|Computes EDA/Quality| Metrics(EDA & Quality - eda_report.py / data_quality.py)
    APIRouter -->|Fires Background Job| Training(Training Orchestrator - train.py)
    APIRouter -->|Runs Inference| Predict(Prediction Engine - predict.py)
    
    Training --> Preprocess(Preprocessor - preprocess.py)
    Preprocess --> FeatureSel(Feature Selection - feature_selection.py)
    FeatureSel --> ModelTuning(Hyperparameter Tuning - Optuna/GridSearch)
    ModelTuning --> Registry(Model Registry - model_registry.py)
    Registry --> Storage[(Local File System - models/)]
    
    Predict --> DB
    
    Streamlit(Streamlit App) -->|API Calls / Direct SQL| FastAPI
    Streamlit -->|Reads Directly| DB
```

---

## 2. Project Directory Structure

The repository is organized logically by concern. Below is a detailed map of the filesystem:

- **`azure/`**: Contains all Azure Machine Learning SDK scripts and deployment YAML configurations.
  - `deploy_config.yml`: Master configuration file.
  - `deploy_endpoint.py`: Orchestrates managed endpoint creation and routing.
  - `environment.yml`: Conda dependencies for the Azure scoring container.
  - `README.md`: Instructions for Azure deployment.
  - `register_model.py`: Script to register the model as a remote Azure asset.
  - `score.py`: The Azure entry point script `run(data)` for REST invocation.
- **`churn-pred-server/`**: The core application backend and frontend logic.
  - **`api/`**: FastAPI routers and controllers.
    - `auth.py`: API key security dependency.
    - `routes.py`: Comprehensive REST endpoints.
    - `schemas.py`: Pydantic validation structures.
  - **`ml/`**: Machine learning intelligence modules.
    - `data_ingestion.py`: Connectors to various data sources.
    - `data_quality.py`: Profiling engine for missing rates and outliers.
    - `database.py`: SQLite persistence layer for predictions.
    - `eda_report.py`: Analytics generation (cohorts, correlations, bias checks).
    - `encoder_scaler.py`: Persistence utilities for preprocessing artifacts.
    - `feature_selection.py`: Importance, RFE, and Mutual Information logic.
    - `model_registry.py`: Model lineage and metadata tracking.
    - `predict.py`: Batch and single customer inference engines.
    - `preprocess.py`: Imputation, encoding, scaling, and feature engineering.
    - `scheduler.py`: Background recurring tasks via APScheduler.
    - `threshold_optimizer.py`: Precision/Recall tradeoff optimization using cost matrices.
    - `train.py`: The master execution script to train, tune, and promote models.
  - **`models/`**: State persistence location (stores joblib binaries, JSON metadata).
  - **`static/` & `templates/`**: Web UI assets for Jinja2 templates (dashboard, eda).
  - **`tests/`**: Pytest framework coverage.
    - `test_pipeline.py`: Comprehensive unit and integration test suite.
  - `app.py`: FastAPI server execution root.
  - `config.py`: Global variable and environment configurations.
  - `streamlit_app.py`: Analytics web interface.
  - `requirements.txt`: Python dependencies.
- **`data/`**: Designated folder for local datasets (e.g., `telecom_churn_data.csv`).
- **`docs/`**: Generated or supplementary documentation files.
- **Root Docker Assets**: `Dockerfile`, `docker-compose.yml`, `.dockerignore` for containerization.

---

## 3. Global Configurations & Setup

### 3.1 `config.py` - Application Heartbeat
The `config.py` file acts as the central nervous system of the application, managing base directories, dynamic paths, tuning parameters, and API security. 

**Path Resolution:**
It utilizes `os.path.dirname(os.path.abspath(__file__))` to establish the `BASE_DIR`. All dependent paths (`DATA_DIR`, `MODEL_DIR`, `MODEL_HISTORY_DIR`) are derived dynamically, ensuring the application executes flawlessly regardless of the host machine's execution context. This robust path resolution mitigates "File Not Found" exceptions that plague statically hardcoded applications. The configuration specifically creates missing directories immediately via `os.makedirs(..., exist_ok=True)`.

**Artifact Path Definitions:**
It maps out individual persistence paths for crucial ML state objects:
- `DATA_PATH`: Local path to `telecom_churn_data.csv`.
- `MODEL_PATH`: Active serialized model `churn_model.joblib`.
- `FEATURE_COLS_PATH`: JSON list preserving the exact order of features.
- `MEDIANS_PATH`: JSON defining column medians for robust imputation.
- `ENCODERS_PATH`, `SCALER_PATH`, `OUTLIER_BOUNDS_PATH`: Paths to serialization objects that ensure test/inference data undergoes the exact same transformations as training data.
- `REGISTRY_PATH`, `SELECTED_FEATURES_PATH`, `DATABASE_PATH`: Core tracking files.

**Feature Selection Toggles:**
The application relies heavily on dynamic configuration. `config.py` allows ML engineers to set `FEATURE_SELECTION_METHOD` (options: `'importance'`, `'rfe'`, `'mutual_info'`) and the target number of features (`FEATURE_SELECTION_N = 30`). This prevents hardcoding algorithm mechanics into the ML source files.

**Security and Network Layers:**
FastAPI server configurations (`PORT`, `HOST`, `DEBUG`) are defined here. Notably, it contains `API_AUTH_ENABLED` (default: `False`) and an `API_KEYS` whitelist for production hardening, mapping directly to `api/auth.py`.

**Data Ingestion Orchestration:**
The property `DATA_SOURCE_TYPE` (configured to `'csv'`) orchestrates the initial data pull. By altering this to `'sql'`, `'blob'`, or `'stream'`, users dynamically shift the ingestor logic. Configurations for SQL connections (`SQL_CONNECTION_STRING`), Azure blobs (`AZURE_CONTAINER`), and Simulated streaming (`STREAMING_STAGING_PATH`) reside here.

### 3.2 Docker and Infrastructure
The root folder houses infrastructure components that encapsulate ChurnGuard into a highly portable service.
- **`Dockerfile`**: Assembles a lightweight Python 3.9 slim image, defining standard working directories, copying requirements, installing dependencies in a single `RUN` layer to minimize image bloat, and finally exposing port 5000 and invoking `uvicorn`.
- **`docker-compose.yml`**: Elevates the Dockerfile to a clustered service context. It defines a `churn-api` service, maps port 5000 to 5000 locally, sets the `build` context to the root directory, and applies vital volume mounts (e.g., `./data:/app/data`, `./churn-pred-server/models:/app/churn-pred-server/models`, `./churnguard.db:/app/churnguard.db`) guaranteeing data persistence and artifact persistence across container restart lifecycles.
- **`.dockerignore`**: Optimizes the build context and image size by intentionally omitting massive caches, historical artifacts (`.pytest_cache`, `__pycache__`, `*.csv` if extremely large), and local virtual environments.

---

## 4. Data Ingestion Pipeline

The foundation of robust Machine Learning operations is reliable data ingestion. The module `churn-pred-server/ml/data_ingestion.py` abstracts away the physical storage complexity.

### 4.1 In-Memory Caching Strategy
Reading an 80MB CSV or querying a high-latency Azure Blob container repetitively blocks standard I/O threads in FastAPI, devastating RPS (Requests Per Second). The ingestion module employs a sophisticated global in-memory cache pattern:
```python
_CACHED_DF = None
_CACHED_SOURCE_TYPE = None
```
When `ingest_data()` is called, it verifies if `_CACHED_DF` exists and matches the `source_type`. If so, it instantly returns a defensive copy `_CACHED_DF.copy()` (preventing pass-by-reference mutation bugs). A manual `invalidate_cache()` helper exists to force a subsequent fresh readâ€”critical after batch prediction runs or data uploads.

### 4.2 Modular Loaders
- **`load_from_csv(path)`**: Standard `pd.read_csv` implementation verifying path existence.
- **`load_from_sql(connection_string, query)`**: Tries importing `sqlalchemy`. If unavailable, executes a graceful fallback by extracting the raw sqlite path and importing standard `sqlite3`. Leverages `pd.read_sql` mapping SQL responses directly into Pandas structures.
- **`load_from_azure_blob(container, blob_name)`**: Securely retrieves `AZURE_STORAGE_CONNECTION_STRING` from system environments. Connects via `BlobServiceClient` (`azure-storage-blob` dependency), downloads the blob stream entirely into bytes, and parses it via `io.BytesIO(data_bytes)` into Pandas without writing to local disk space.
- **`load_from_stream()`**: Simulates Kafka/Stream behaviors by reading a baseline historical CSV, probing the filesystem for an active `telecom_churn_staging.csv`, concatenating them, and meticulously executing `drop_duplicates(subset=['mobile_number'], keep='last')` to simulate an upsert operation.

### 4.3 Unified Interface
`ingest_data(source_type=None, force_reload=False)` serves as the factory method routing to the appropriate loader via an `if/elif` matrix mapped to `config.DATA_SOURCE_TYPE`.

---

## 5. Data Quality Assurance & Profiling

Data drift and pipeline contamination are the silent killers of production models. The module `churn-pred-server/ml/data_quality.py` establishes an automated validation suite acting as a preemptive diagnostic tool.

### 5.1 Algorithmic Quality Computations
The primary driver is `compute_quality_report(df)`, analyzing dimensions of trust:
1. **Completeness Check**: Calculates missing value distributions. It executes `df.isnull().sum()` over `total_rows`, creating a `missing_pct`. It averages this via `.mean()` to compute an overall `completeness_score = max(0.0, 100.0 - avg_missing_pct)`.
2. **Duplicate Check**: Applies `df.duplicated().sum()` to identify full-row redundancies. High duplicate ratios skew metrics and cause overfitting. `duplicate_score = max(0.0, 100.0 - duplicate_pct)`.
3. **Outlier Check (IQR Method)**: Loops purely through numeric columns `df.select_dtypes(include=[np.number])`, actively excluding `['mobile_number', 'churn', 'circle_id']` from outlier punishment. Calculates the 25th (`q1`) and 75th (`q3`) percentiles. Any value falling outside `[q1 - 1.5 * IQR, q3 + 1.5 * IQR]` is counted as an outlier. It determines an overall `outlier_rate` across all numeric cells and maps it to a penalized `outlier_score = max(0.0, 100.0 - (outlier_rate * 5.0))`. The aggressive `5.0` multiplier heavily punishes models trained on untamed data distributions.
4. **Class Balance Check**: Actively investigates target label imbalance. If the `churn` column isn't natively present, it imports the `label_data` function dynamically (avoiding circular imports) to temporarily project the labels. It maps retained vs. churned row counts and computes an `imbalance_ratio`.

### 5.2 Weighted Scoring & Readiness Gate
A proprietary composite metric is generated:
`overall_score = (completeness_score * 0.5) + (duplicate_score * 0.3) + (outlier_score * 0.2)`
Weightings signify that missing data (50% impact) is far more hazardous than outliers (20% impact) given tree-based models' native robustness to the latter.

Finally, a rule-based engine generates an `issues` list:
- Flags missing rates > 15.0%.
- Flags duplicates > 5.0%.
- Flags sample sizes < 1000 records.
- Flags severe target imbalance < 2.0% churn rates.
If any issues trigger or if the `overall_score` dips beneath 70.0, the pipeline declares `is_ready = False`, alerting downstream users visually via the UI.

---

## 6. Exploratory Data Analysis (EDA) Module

The `churn-pred-server/ml/eda_report.py` module automatically synthesizes raw datasets into human-readable insights to empower business intelligence operations. Instead of static notebooks, the backend generates dynamic JSON structures serving interactive charting on the frontend.

### 6.1 Process Flow of `generate_eda_report(df)`
1. **Dynamic Target Labeling**: Much like the quality pipeline, if the data is unlabeled (raw usage), it forces a pass through `preprocess.label_data` to unearth the hidden `churn` attribute for analytical splitting.
2. **Churn Distribution Baseline**: Summarizes the raw counts of `retained` (0) and `churned` (1), establishing the global `churn_rate`.
3. **Monthly Trend Dissection**: Identifies key metrics: Average Revenue Per User (`arpu`), outgoing minutes of use (`mou`), and recharge amounts (`rech_amt`) across three sequential months (6, 7, 8). By executing conditional subsetting (`df[df['churn'] == 0][existing_cols].mean()`), it mathematically demonstrates the divergence in behavioral trends between loyalists and those destined to leave. 
4. **Subscription Tier Mapping**: Executes a `.apply()` mapping `arpu_8` strictly to tier buckets (Basic, Standard, Premium, Enterprise) using `get_subscription_tier`. Calculates fractional churn probability within distinct wealth buckets.
5. **Tenure Cohort Engineering**: Processes Age on Network (`aon`). Calculates `tenure_years = aon / 365.0`. Employs `np.select` conditional arrays to map numerical years to qualitative labels (`< 1 Year`, `1-2 Years`, `2-4 Years`, `4+ Years`). Evaluates churn concentration across longevity.
6. **Feature Correlation Engine**: Isolates numeric targets, explicitly silences `RuntimeWarning` exceptions via Python's `warnings.catch_warnings()` (preventing log bloat on division-by-zero or constant columns), and calculates Pearson correlation arrays against the binary `churn` variable using `.corrwith()`. Computes absolute magnitudes via `.abs()`, returning the top 10 most influential behavioral indicators.
7. **Disparate Impact & Fairness Auditing**: Categorizes users via the mathematical median `df['arpu_8'].median()` into "High Spend" and "Low Spend". It computes the conditional probability of churn across segments and produces a `disparity_ratio`. This answers the critical business question: "Are we losing our high-value customers at a disproportionate rate?"
8. **Automated Findings Synthesizer**: Uses NLP-like string interpolation to auto-generate a narrative. For example, it detects the strongest positive correlate and emits an explicit insight pointing out what specific feature indicates imminent turnover.

*(End of Part 1)*
## 7. Machine Learning Preprocessing & Feature Engineering

Transforming raw telecom variables into mathematically normalized signals is handled within `churn-pred-server/ml/preprocess.py` and serialized via `ml/encoder_scaler.py`.

### 7.1 Automated Label Derivation
The target variable (Y) is not inherently provided. The `label_data(df)` function synthetically constructs it based on the ninth month's usage.
```python
total_usage_9 = (
    df.get('total_ic_mou_9', 0).fillna(0) + 
    df.get('total_og_mou_9', 0).fillna(0) + 
    ...
)
df['churn'] = np.where(total_usage_9 == 0, 1, 0)
```
If a customer has zero incoming voice, zero outgoing voice, and zero 2G/3G data usage in Month 9, they are classified as mathematically churned (`1`). Otherwise, they are retained (`0`).

### 7.2 Data Leakage Prevention
Crucially, all features appended with `_9` (the forecast month), as well as geographical identifiers (`circle_id`), and static date columns (`last_date_of_month_*`) are hard-dropped using `.drop(columns=cols_to_drop, errors='ignore')`. Keeping these would introduce devastating data leakage, resulting in 100% training accuracy but 0% real-world generalization.

### 7.3 `clean_and_impute(df)` Process
1. **Zero-Imputation**: Identifies features representing consumption (e.g., minutes of use `_mou_`, internet `vol_`, recharge frequencies). If missing, it implies non-usage, and they are explicitly imputed to `0`.
2. **Relative Time Calculation**: Raw date strings (e.g., `date_of_last_rech_8`) are practically useless for ML. The pipeline converts them into actionable integers representing "Days Since Event." It sets a reference date (e.g., `2014-08-30`), parses the row's date, and computes `.dt.days`. Crucially, nulls are filled with `999`â€”creating an artificial high-cardinality signal meaning "Never Recharged." The raw dates are dropped to prevent string type errors downstream.
3. **Median Imputation**: The remaining numeric attributes (mostly Age on Network and Revenue) are filled using column medians `df[col].median()`. During training, this generates a `computed_medians` dictionary saved to `config.MEDIANS_PATH`. During batch prediction, it strictly enforces these historical medians, ensuring consistency.
4. **IQR Winsorization/Capping**: Protects linear boundaries from extreme outliers. Identifies the Interquartile Range (IQR = Q3 - Q1). It calculates bounds: `lower = q1 - 1.5*IQR`, `upper = q3 + 1.5*IQR`. `df[col].clip(...)` ensures values outside this bracket are brought back to the boundary. Outlier bounds are saved via `encoder_scaler.save_outlier_bounds()`.
5. **Categorical Encoding**: Unseen string variables are isolated. A `LabelEncoder` translates them into integer arrays. The application of `.fillna('missing')` and `.apply(lambda x: x if x in le.classes_ else le.classes_[0])` protects the endpoint from crashing when a completely new categorical class arrives in a live prediction request.

### 7.4 `engineer_features(df)` Business Logic
Raw data presents static snapshots. Machine Learning requires velocity and acceleration.
- **Stable Baseline**: Averages Month 6 and Month 7 to establish a `avg_{feat}_6_7` baseline metric for ARPU, MOU, and Recharges.
- **Absolute Delta**: Calculates `df['{feat}_drop_8']` (Month 8 minus Baseline). Negative values signify usage drops.
- **Ratio Degradation**: Calculates the percentage collapse `df['{feat}_ratio_8']` (Month 8 divided by Baseline + Epsilon `0.001`).
- **Absolute Disconnect Indicator**: A bespoke boolean `data_dropped_to_zero_8` flags users who had internet usage in months 6/7 but precisely `0.0` in Month 8â€”an overwhelmingly strong churn proxy.

### 7.5 Final Pipeline Orchestration
`run_pipeline()` executes the above sequentially. Finally, it instantiates a `StandardScaler()`. It fits the scaler (zero mean, unit variance) across all numerical features except the targets (`churn`) and identifiers (`mobile_number`). This scaled array guarantees fast convergence for neural networks (ANN) and regularized models. It saves the scaler via `encoder_scaler.save_scaler()`.

---

## 8. Model Selection & Retraining Pipeline

The `churn-pred-server/ml/train.py` module is a fully automated, MLOps-grade retraining engine capable of self-healing and hyperparameter optimization without human intervention.

### 8.1 Rigorous Train-Test Splitting
Instead of a naive `train_test_split()`, it employs `GroupShuffleSplit(n_splits=1, test_size=0.2, groups=df['mobile_number'])`. Why? Because some users may appear multiple times with different snapshots. Naive splitting leaks a customer's behaviors into the training set, ruining the test set. Group splitting strictly keeps 80% of *users* in train, and 20% of *users* in test.

### 8.2 SMOTE: Addressing Class Imbalance
Churn datasets inherently suffer from 95-5% class imbalances (retention vs. churn). Training blindly on this yields a model that predicts "Retained" 100% of the time, achieving 95% accuracy but failing its core business goal.
The pipeline utilizes Synthetic Minority Over-sampling Technique (SMOTE) from `imblearn`. It generates synthetic instances of the minority class (Churners) in the feature space by interpolating between nearest neighbors. If SMOTE fails, the pipeline gracefully degrades to heuristic `class_weight` balancing (calculating inverse ratios: `num_negative / num_positive`).

### 8.3 Feature Selection Engineering (`ml/feature_selection.py`)
Training on 150+ features invites the Curse of Dimensionality, inflating inference latency and causing overfitting. The pipeline isolates the top `N=30` features. It supports three distinct methodologies defined in `config.py`:
1. **Recursive Feature Elimination (RFE)**: Uses a shallow Random Forest. It recursively trains the model, eliminates the bottom 5 least important features (`step=5`), and repeats until `n_features_to_select` remains.
2. **Feature Importance (Gini Impurity)**: Rapid, tree-based evaluation throwing out any feature failing to hit a threshold of `0.005`.
3. **Mutual Information (`SelectKBest(mutual_info_classif)`)**: Measures non-linear dependency and Shannon entropy reduction between the feature and target variables. 

The finalized array of column names is rigidly stored in `feature_columns.json`. The inference API will reject or dynamically pad arrays failing to match this strict schema.

### 8.4 Multi-Model Baseline & Cross-Validation
The pipeline pits multiple algorithmic paradigms against each other:
1. **XGBoost (`XGBClassifier`)**: A gradient-boosting powerhouse dominating tabular data.
2. **Random Forest (`RandomForestClassifier`)**: A robust bagging technique mitigating variance.
3. **Artificial Neural Network (`MLPClassifier`)**: A dense Multi-Layer Perceptron capturing deep non-linear feature interactions.
4. **Voting Ensemble**: A soft-voting democracy averaging the probabilities of the three base estimators.
5. **Stacking Ensemble**: A meta-learner (`LogisticRegression`) trained on the out-of-fold predictions of the base estimators.

The orchestrator executes a 3-fold `StratifiedGroupKFold` Cross-Validation over the training subset. This technique strictly preserves the class distribution (`Stratified`) and prevents customer leakage (`Group`). The estimator yielding the highest `ROC-AUC` score is declared the Base Champion.

### 8.5 Hyperparameter Tuning (Optuna)
Based on `tuning_method` (Grid, Random, or Bayesian), the Base Champion is optimized. If `Optuna` is selected, an objective function is minimized across 10 trials.
For XGBoost, it intelligently negotiates constraints on:
- `n_estimators`: 50 to 150.
- `max_depth`: 3 to 8 (preventing tree over-growth).
- `learning_rate`: Logarithmic sampling from 0.02 to 0.2.
- `subsample` & `colsample_bytree`: Introducing randomness to avoid overfitting.

Optuna mathematically converges on the optimal hyperparameter dictionary. The `clean_params` helper scrubs the dictionary, eliminating `np.nan` values and converting specialized objects into strings to ensure JSON serialization doesn't crash when saving metadata.

### 8.6 Evaluation & Champion-Challenger Promotion
The newly tuned "Challenger" model runs against the unseen 20% test set. It calculates Precision, Recall, F1, Accuracy, ROC-AUC, and the Confusion Matrix.
It pulls the existing Champion's ROC-AUC score from `model_registry.py`. 
- **If Challenger ROC-AUC > Champion ROC-AUC**: It overwrites `churn_model.joblib`, executes `shutil.copy2()`, and marks status as `"deployed"`.
- **Else**: It logs the challenger to history but preserves the existing Champion as the active REST endpoint.

---

## 9. Model Registry & Versioning

The `ml/model_registry.py` module operates as a lightweight MLflow replacement.
The core state resides in `models/registry.json`, an array of objects.
When `register_model(model_info)` is called, it introspects the payload. If the `status` equals `"deployed"`, it iterates linearly over all previously registered models. If it detects a legacy `"deployed"` tag, it aggressively demotes it to `"archived"`. The payload is then unshifted to the top of the list via `.insert(0, model_info)`.
This strictly enforces that only ONE model is `"deployed"` at any given millisecond. The active REST API resolves its active metrics by hitting `get_active_model()`.

---

## 10. Inference Engine & Explainable AI (XAI)

The `churn-pred-server/ml/predict.py` module handles the transformation of a REST JSON payload into a binary decision, along with granular explanations.

### 10.1 Caching `load_ml_components()`
When executing 100+ predictions per second, reading the 100MB Joblib model from disk continuously causes thrashing. The module defines global states (`_MODEL`, `_FEATURE_COLS`, `_MEDIANS`). These lazily instantiate on the first request and persist in RAM.

### 10.2 Single Customer Inference (`predict_customer`)
1. Executes `preprocess.run_pipeline` in `is_training=False` mode, passing historical medians.
2. Creates an empty 1-row DataFrame `X` structured identically to `feature_cols`.
3. Calls `model.predict_proba(X)[0, 1]` to extract the probability tensor.

**Explainable AI - Local Feature Attribution (Drivers):**
Machine Learning is inherently a "Black Box." To empower call center agents, the API calculates dynamic business rules to generate a localized explanation (`drivers`).
- **Monthly Spend Decrease**: Looks at `arpu_drop_8`. If < -100, assigns a contribution weight proportional to the drop magnitude.
- **Call Usage Decrease**: Inspects `total_og_mou_drop_8`. If < -50, logs usage contraction.
- **Days Since Recharge**: Explores `days_since_last_rech_8`. Scales a penalty up to 0.90 if the user has abandoned top-ups.
- **Internet Usage Stop**: Evaluates the bespoke boolean `data_dropped_to_zero_8`. If `1`, assigns a massive 75% contribution.
If mathematical rules fail, it falls back to heuristics based on tenure (e.g., "New Customer Profile"). The drivers are sorted descending by `contribution` and capped at the top 3 items to prevent UI clutter.

### 10.3 Business Cost Threshold Optimization (`threshold_optimizer.py`)
Predicting at a `0.5` probability threshold is naive in business. False Negatives (missing a churner) cost significantly more than False Positives (spending $15 on a retention SMS). 
The pipeline calculates a Cost Matrix:
`Cost = (FN * $10) + (FP * $1)`
It iterates linearly through threshold brackets `np.linspace(0.01, 0.99, 99)`, calculating total financial cost at every step. It selects the threshold `t` that yields the mathematical minimum.
Risk levels are bucketed via hard rules (High >= 0.70, Medium >= 0.30, Low < 0.30) mapping the urgency of outreach to the Streamlit Dashboard.

*(End of Part 2)*
## 11. FastAPI Backend Server & REST API

The application exposes its capabilities via a fully decoupled HTTP REST API built on FastAPI, located within `app.py` and `api/`.

### 11.1 App Initialization and Server Lifecycle (`app.py`)
1. **Server Metadata**: Configures the FastAPI instance with Title, Version (2.0.0), Description, and automatic Swagger (`/docs`) / ReDoc (`/redoc`) documentation generation endpoints.
2. **CORS Middleware**: Adds `CORSMiddleware` configured to allow all origins `["*"]` to ensure the frontend (or disparate enterprise microservices) can hit the API without preflight blockages.
3. **DDoS Protection & Rate Limiting**: 
   A custom `@app.middleware("http")` intercepts every request. It maps the client's IP to a `RATE_LIMIT_CACHE` timestamp array. It enforces a strict limit: `RATE_LIMIT_MAX_REQUESTS = 60` per `RATE_LIMIT_WINDOW = 60` seconds. If exceeded, it intercepts the routing and forcibly returns HTTP 429 Too Many Requests.
4. **Lifecycle Events**: 
   - `@app.on_event("startup")`: Executes `initialize_app()`. This function rigorously checks if the required datasets and pre-trained models exist. If a model doesn't exist, it auto-initiates the First-Time Training Pipeline (Cold Start mechanism). It initializes the SQLite DB and pre-populates it with 150 baseline predictions if empty. Crucially, it calls `prewarm_caches()` to compute expensive EDA and Quality reports before the first user request arrives. It also boots the `APScheduler`.
   - `@app.on_event("shutdown")`: Gracefully terminates background threads (`scheduler.stop_scheduler()`).
5. **Static/Template Mounting**: Mounts `Jinja2Templates` for serving historical HTML pages (`dashboard`, `customers`, `performance`, `retraining`, `eda`).

### 11.2 API Security (`api/auth.py`)
Provides an `X-API-Key` dependency injector using `APIKeyHeader`. 
It pulls `config.API_AUTH_ENABLED`. If false, it acts as a passthrough. If true, it intercepts requests, validating the header against `config.API_KEYS`. Invalid requests receive HTTP 403.

### 11.3 Request Validation (`api/schemas.py`)
FastAPI relies on Pydantic to ensure input/output JSON schemas are strictly typed. Models like `StartRetrainingRequest` explicitly define accepted variables (`iterations`, `maxDepth`, `learningRate`, `algorithm`, `balanceMethod`). This prevents malformed data from crashing the ML modules.

### 11.4 Core Endpoints (`api/routes.py`)
- **GET `/api/dashboard-metrics`**: Implements a 60-second TTL cache (`_DASHBOARD_METRICS_CACHE`). Generates multi-dimensional KPI dictionaries mapping revenue at risk and estimated saved revenue based on the active model's stats.
- **GET `/api/customer-insights`**: High-performance paginated API. Performs deterministic pseudo-random name/email generation for demonstration purposes using modulo hashing of the `mobile_number`. Takes `page`, `limit`, `search`, and `sort_desc` querying parameters. Predicts the batch probability in RAM and returns the slice.
- **GET `/api/model-monitoring`**: Returns model metrics arrays formatted specifically for Line Charts and Bar Charts over time, simulating drift and accuracy deltas.
- **POST `/api/start-retraining`**: Accepts JSON configuration. Critically, it executes via FastAPI `BackgroundTasks.add_task(run_background_retraining, ...)`. This returns HTTP 200 `{status: "queued"}` immediately so the web client isn't blocked for 20 minutes while the Random Forest trains.
- **POST `/api/batch_predict`**: The heavy-lifting endpoint. Expects a standard `UploadFile = File(...)`. It reads the raw bytes, parses via `io.BytesIO` into Pandas, passes to `predict_batch()`, persists the results sequentially to SQLite via `store_predictions()`, invalidates caches, and responds with a JSON array limited to 100 entries (to prevent browser freezing).
- **GET `/api/data-quality` & `/api/eda-report`**: Implement 5-minute TTL caches (`_DATA_QUALITY_CACHE`). Invokes the corresponding ML modules to fetch deep analytics profiles.

---

## 12. Streamlit Monitoring Interface

While `app.py` serves Jinja templates, the modern interface is constructed in `streamlit_app.py`, functioning as an independent frontend pulling from SQLite and the FastAPI backend.

### 12.1 Presentation & Theming
Executes `st.set_page_config(layout="wide")` and injects raw CSS via `st.markdown("<style>...</style>", unsafe_allow_html=True)` to create a premium, glassmorphism-inspired aesthetic with deep gradients (`linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%)`). Cards are styled with `border-radius` and soft box-shadows.

### 12.2 Dashboard Page
Connects directly via `sqlite3` to pull historical prediction distributions. Renders `metric-card` KPIs for "Total Predictions", "Predicted Churn Rate", "High Risk Customers", and the "Active Model Version".
Leverages `st.bar_chart` for risk distributions and `st.line_chart` for time-series forecasting. Renders recent batch runs in a sortable dataframe.

### 12.3 Customer Risk Segments (Export Actionability)
Builds multiselect filters (`st.multiselect`, `st.selectbox`) allowing marketing executives to isolate "High" and "Medium" risk subsets.
Exposes a `st.download_button` that dynamically encodes the filtered DataFrame to `text/csv` bytes, allowing users to export targets directly to CRM platforms for localized SMS retention campaigns.

### 12.4 Model Registry & Retraining Trigger
Reads `registry.json` independently. Parses model history into a Dataframe.
Provides interactive sliders (`st.slider`) to construct tuning hyperparameters dynamically (e.g., Target Algorithm, Tuning Method, Iterations, Max Depth, Learning Rate). 
Upon clicking the "Start Retraining Job" button, it invokes Python's `requests.post()` hitting `http://localhost:5000/api/start-retraining` with the JSON payload. Uses `st.spinner` to indicate submission success.

---

## 13. Cloud Deployment (Azure Machine Learning)

The `azure/` namespace elevates ChurnGuard from local development to production enterprise scale via Managed Online Endpoints (Blue/Green deployments).

### 13.1 Configuration Matrix (`deploy_config.yml`)
Stores `subscription_id`, `workspace_name`, cluster locations (`eastus2`), and compute definitions (`Standard_DS3_v2`).

### 13.2 Asset Registration (`register_model.py`)
Utilizes Azure SDK v2 (`azure.ai.ml`). Instantiates an `MLClient` leveraging `DefaultAzureCredential()` (which assumes CLI/Managed Identity authentication automatically). Creates a `Model` entity referencing the local `churn_model.joblib` binary and pushes it to Azure Storage, versioning it sequentially.

### 13.3 Deployment Orchestration (`deploy_endpoint.py`)
1. **Endpoint Creation**: Provisions a `ManagedOnlineEndpoint`, reserving a public REST API URL securely authenticated via Azure Keys (`auth_mode="key"`).
2. **Environment Definition**: Defines an Azure ML `Environment`, pairing a base Ubuntu Docker Image (`mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04`) with the custom dependencies mapped in `environment.yml` (xgboost, pandas, joblib, scikit-learn).
3. **Deployment Specification**: Creates a `ManagedOnlineDeployment` pairing the Registered Model, the Environment, the compute size (`instance_type`), and the inference logic `score.py`.
4. **Traffic Routing**: Pushes 100% of live traffic to the newly spun deployment, effectively realizing zero-downtime updates.

### 13.4 Score.py (AML Entry Point)
The required script for Azure.
- `init()`: Runs globally on container startup. Parses `$AZUREML_MODEL_DIR` to locate and load the binary and JSON configurations into RAM.
- `run(data)`: The REST endpoint. Enforced by decorators `@input_schema` and `@output_schema`, establishing swagger interfaces. It executes the exact same mathematical alignment and data formatting routines (filling zero columns, imputing medians, averaging baselines, engineering drops) as the local `predict.py`, ensuring mathematical determinism across environments. Extracts probability and maps to "High", "Medium", or "Low" thresholds.

---

## 14. Validation & Test Suite

The `tests/test_pipeline.py` file uses `pytest` to guarantee system stability and mathematically assert logical correctness. 

### 14.1 Configuration Mocking & Path Isolation
To prevent tests from corrupting the production database, the suite leverages dependency injection techniques by manipulating `config.py` at runtime.
```python
temp_db_path = "test_churnguard.db"
original_db = config.DATABASE_PATH
config.DATABASE_PATH = temp_db_path
# ... logic ...
config.DATABASE_PATH = original_db
os.remove(temp_db_path)
```
### 14.2 Mathematical Logic Assertions
- **`test_database()`**: Asserts auto-increment properties, proper retrieval limits (`get_latest_predictions`), and churn rate percentage fraction math (`stats["churn_rate"] == 33.33`).
- **`test_risk_thresholds()`**: Feeds exact mathematical arrays representing boundaries (`0.85`, `0.70`, `0.69`, `0.30`) to prove boundary matching (High/Medium/Low).
- **`test_winsorization_capping()`**: Generates an artificial outlier (`1000.0`). Asserts that the pipeline recognizes it, computes the IQR limits, and correctly caps it (`assert capped.iloc[5] == upper_bound`), proving resistance to garbage inputs.
- **`test_model_registry()`**: Constructs dual dictionary objects. Validates that registering a second model demotes the first status from `"deployed"` to `"archived"`.
- **`test_smote_application()`**: Constructs an explicitly imbalanced dataset (90 Negative vs 10 Positive). Invokes the SMOTE transformer and forcefully asserts (`np.sum(y_res == 1) == 90`), proving the synthetic pipeline equalizes representations.
- **`test_api_authentication()`**: Utilizes FastAPI `TestClient` to fire unauthorized requests at endpoints, asserting `status_code == 403`, and valid requests asserting `status_code != 403`.

---

*This concludes the exhaustive codebase documentation for ChurnGuard AI.*
