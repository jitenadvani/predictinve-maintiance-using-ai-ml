# Detailed Viva Preparation Guide

Project: Pump Vibration AI Studio (`Model_Training_Software-main`)

This document is designed for external viva preparation.
It is technical, code-grounded, and intentionally structured as a deep reference instead of a generic README.
It explains what is built, how it works, why design choices were made, and how to defend each decision.

---

## 1. Project Objective and Scope

### 1.1 Problem Being Solved
The software is a local AI platform for predictive maintenance on pump vibration data.
The key goal is to detect healthy vs faulty machine behavior using model-based inference and operational dashboards.

### 1.2 Core Capabilities
- dataset ingestion from CSV and industrial TXT logs
- normalization to fixed feature contract (`Parameter-1` .. `Parameter-19`)
- supervised, neural, and unsupervised training
- artifact versioning and model registry
- unknown/out-of-distribution detection
- health-index based operational alerting
- R&D drift and consistency diagnostics
- super training for 63 fault combinations

### 1.3 What Is Special in This Implementation
- consistent feature naming contract across modules
- train-inference parity by serializing preprocessor in artifact
- hybrid unknown detection (`anomaly score` + `low confidence`)
- dual operational health models (app and dashboard branch)
- graceful optional dependency fallback (XGBoost, CatBoost, TensorFlow)

---

## 2. Repository Map and Runtime Entry Points

### 2.1 Main Entry Files
- `app.py`:
  - primary Streamlit application
  - trains models, runs inference, compares models, manages registry, logs activity
- `dashboard.py`:
  - operational dashboard-focused experience
  - machine-level health and critical alert visualization

### 2.2 Core Backend Modules (`src/`)
- `src/config.py`: directory and path governance (per-user storage isolation)
- `src/auth.py`: user signup/login/password reset with hashed credentials
- `src/storage.py`: dataset registration and dataset metadata lifecycle
- `src/data_validation.py`: training and inference payload validation
- `src/models.py`: model factory and algorithm definitions
- `src/training.py`: supervised and unsupervised training engines
- `src/inference.py`: batch/chunk inference execution
- `src/model_registry.py`: model registry dataframe and export bundles
- `src/rnd_analysis.py`: drift, continuity, mismatch, and similarity analytics
- `src/super_training.py`: super-combo training (63 binary combination models)
- `src/txt_converter.py`: parse industrial TXT blocks into 19-parameter rows
- `src/activity_logs.py`: structured activity logs in JSONL format

### 2.3 Desktop Launch Components
- `Launch_GUI_App.bat`:
  - discovers Conda executable
  - runs launcher in `ml_env`
- `desktop_gui_launcher.py`:
  - starts Streamlit on localhost
  - waits for readiness
  - opens pywebview native window
  - fallback to browser app-window mode if required

---

## 3. Technical Dependency and Import Matrix

This section directly answers: "which library is imported where, and used for what?"

### 3.1 Standard Library Imports and Usage
- `json`: registry files, preferences, auth user store, logs, metadata export
- `re`: token sanitization, regex parsing of TXT blocks, version-name patterns
- `zipfile`: export bundle generation (`model bundle zip`)
- `pathlib.Path`: path-safe file IO and project-relative path control
- `datetime`: timestamping artifacts, logs, dataset versions
- `time.perf_counter`: training runtime measurement
- `collections.abc.Callable`: typed progress callbacks
- `itertools`: generate label combinations in super training
- `base64`: embed siren audio in alert banner HTML
- `hashlib` + `secrets`: secure password hash + random salt generation

### 3.2 External Libraries (Exact Purpose)

#### UI / Visualization
- `streamlit`: UI runtime, widgets, state, table rendering, downloads
- `plotly.express` / `plotly.graph_objects`: charts, trends, dashboards
- `plotly.subplots.make_subplots`: multi-panel dashboard plots

#### Data Engine
- `pandas`: dataframe operations, IO, aggregation, crosstabs, comparisons
- `numpy`: quantiles, vectorized thresholds, numerical transformations

#### ML Core (scikit-learn)
- preprocessing:
  - `SimpleImputer`, `StandardScaler`, `Pipeline`, `ColumnTransformer`
- model selection / evaluation:
  - `train_test_split`, `StratifiedKFold`, metrics suite
- model families:
  - `RandomForestClassifier`, `DecisionTreeClassifier`, `KNeighborsClassifier`
  - `MLPClassifier`, `IsolationForest`, `OneClassSVM`, `KMeans`
- utilities:
  - `clone` for CV re-fit and repeated combo training
  - `DummyClassifier` for degenerate one-class split fallback

#### Model Persistence
- `joblib`: save and load model artifacts and exported subcomponents

#### Optional Model Stacks
- `xgboost.XGBClassifier`: boosted tree classifier (if installed)
- `catboost.CatBoostClassifier`: boosted tree classifier (if installed)
- `tensorflow.keras`: Dense/LSTM neural model definitions (if installed)
- `scikeras.wrappers.KerasClassifier`: sklearn interface bridge for TF models
- `pywebview`: native desktop window wrapper for GUI launch

### 3.3 Optional Dependency Fallback Strategy
Implemented in `src/models.py` with guarded imports:
- if XGBoost import fails -> omit xgboost from selectable models
- if CatBoost import fails -> omit catboost from selectable models
- if scikeras/tensorflow import fails -> omit tensorflow_dense/tensorflow_lstm

Result: core training still works with sklearn-only environment.

### 3.4 Requirements File and Purpose Mapping
`requirements.txt` includes:
- `streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`
- `xgboost`, `catboost`, `plotly`, `kaleido`
- `pywebview`, `scikeras`, `tensorflow`

Minimal functional stack: first five packages.
Full feature stack: all packages.

---

## 4. Data Contract and Schema Engineering

### 4.1 Canonical Feature Schema
The software standardizes ingestion into:
- `Time`
- `Parameter-1` .. `Parameter-19`
- `Label` (training target; optional for some analysis/inference workflows)

### 4.2 Parameter Mapping from TXT Parser
From `src/txt_converter.py`:
- `Parameter-1` = RMS
- `Parameter-2` = PP
- `Parameter-3` = Kurtosis
- `Parameter-4..19` = frequency/magnitude pairs from Peak-1..Peak-8
  - pattern: F1/M1, F2/M2, ..., F8/M8

This preserves your project requirement: keep original Parameter names in main pipeline.

### 4.3 Time Normalization
`normalize_time()` tries:
- `%m/%d/%Y %I:%M:%S %p`
- `%m/%d/%Y %H:%M:%S`
- `%d/%m/%Y %H:%M:%S`

Output normalized to `%d/%m/%Y %H:%M:%S` when parse succeeds.

### 4.4 Label Mapping
Core mapping used in multiple modules:
- 0 -> Normal_Mode
- 1 -> Seal Failure
- 2 -> Bearing
- 3 -> Shaft Misalignment
- 4 -> Unbalance_impeller
- 5 -> Cavitation

### 4.5 Why Stable Naming Matters
- avoids train-infer feature mismatch
- enables reusable artifact schema
- supports deterministic export/import compatibility
- prevents accidental renaming drift between modules

---

## 5. Validation Layer (Pre-Training and Pre-Inference)

### 5.1 Training Validation (`validate_training_dataframe`)
Checks:
- dataframe is non-empty
- target column exists
- target has at least 2 classes
- there is at least one usable feature after filtering time-like columns
- warns if numeric conversion creates >50% NaN in features

### 5.2 Inference Validation (`validate_inference_dataframe`)
Checks:
- expected feature columns must exist
- warns for extra ignored columns
- rejects empty inference dataset

### 5.3 New Batch Validation (`validate_new_training_batch`)
Checks:
- missing/extra columns compared to baseline
- target presence
- target missing ratio warning (>5%)
- warns if numeric conversion null ratio too high (>40%)

### 5.4 Time-Like Column Detection Rule
Time-like exclusion is triggered when:
- datetime parse ratio >= 0.95
- OR column name contains `time/date/timestamp` with parse ratio >= 0.3

---

## 6. Preprocessing and Feature Engineering Pipeline

### 6.1 Pipeline Components
In `src/training.py` and `src/super_training.py`:
- `SimpleImputer(strategy="median")`
- `StandardScaler()`
- wrapped in sklearn `Pipeline`
- applied through `ColumnTransformer`

### 6.2 Why Median Imputation
- robust against outliers compared to mean
- deterministic and lightweight
- suitable for noisy industrial sensor frames

### 6.3 Why Standardization
- KNN, SVM, KMeans rely on distance metrics
- neural optimization benefits from scaled inputs
- improves cross-model comparability in leaderboard

### 6.4 Train-Inference Parity Principle
Artifact stores exact fitted preprocessor object.
Inference always uses saved preprocessor from artifact.
This prevents "train and inference transformed differently" failure class.

---

## 7. Supervised Training Engine (Deep Dive)

Module: `src/training.py`, function `train_supervised()`.

### 7.1 Execution Flow
1. schema extraction and time-like feature exclusion
2. train/test split (stratified)
3. label encoding
4. fit preprocessing on train split
5. transform train/test with same preprocessor
6. fit selected model(s)
7. compute train/test metrics
8. compute generalization gap
9. optional stratified CV metrics
10. fit unknown detector and confidence threshold
11. persist artifact with metadata and reports

### 7.2 Metrics Computed
- accuracy
- precision_macro
- recall_macro
- f1_macro
- train metrics (same metric set)
- confusion matrix
- classification report

### 7.3 Cross-Validation
`_compute_cv_scores()`:
- stratified K-fold
- folds bounded by smallest class count
- returns mean and std of fold macro-F1

### 7.4 Fit Health Rule (`_assess_fit_health`)
- overfit_risk: `train_f1 - test_f1 > 0.12`
- underfit_risk: `test_f1 < 0.55`
- unstable_cv: `cv_f1_std > 0.10`
- else healthy

### 7.5 Unknown Detector in Supervised Artifact
`_fit_unknown_detector()`:
- IsolationForest with `n_estimators=200`, `contamination=0.02`
- score threshold = 0.5 percentile (`quantile 0.005`) on train scores

Confidence threshold (if `predict_proba` available):
- 1 percentile (`quantile 0.01`) of train max-class probability

## 8. Unsupervised Training Engine (Deep Dive)

Module: `src/training.py`, function `train_unsupervised()`.

### 8.1 Preconditions
- `normal_label` must be provided
- at least 20 rows of normal class required for training

### 8.2 Execution Logic
1. preprocess full dataset structure
2. filter normal rows for unsupervised fit
3. fit selected unsupervised model on normal-only frame
4. infer anomaly over all rows
5. evaluate anomaly flags against binary truth (`label != normal`)
6. save artifact + anomaly ratio + fit health

### 8.3 Unsupervised Metrics
- accuracy
- precision_macro
- recall_macro
- f1_macro
- predicted_anomaly_ratio

### 8.4 Unsupervised Fit Health Rule
`_assess_unsupervised_fit_health()`:
- underfit_risk if f1_macro < 0.55
- over_alerting_risk if anomaly_ratio > 0.70
- under_alerting_risk if anomaly_ratio < 0.005
- else healthy

---

## 9. Model Catalog with Technical Notes

### 9.1 Supervised / Neural Model Set (`src/models.py`)

#### Random Forest (`random_forest`)
- `n_estimators=300`
- `class_weight=balanced_subsample`
- good general baseline for tabular fault data

#### Decision Tree (`decision_tree`)
- `class_weight=balanced`
- interpretable splits but higher variance risk

#### KNN (`knn`)
- `n_neighbors=11`
- `weights=distance`
- `metric=minkowski, p=2` (Euclidean)

#### XGBoost (`xgboost`, optional)
- `n_estimators=300`
- `max_depth=6`
- `learning_rate=0.05`
- `subsample=0.9`
- `colsample_bytree=0.9`

#### CatBoost (`catboost`, optional)
- `iterations=400`
- `learning_rate=0.05`
- `depth=6`
- `verbose=False`

#### MLP Classifier (`mlp_classifier`)
- hidden layers `(128, 64)`
- `activation=relu`
- `max_iter=300`
- `early_stopping=True`

#### TensorFlow Dense (`tensorflow_dense`, optional)
Architecture:
- Input -> Dense(256, relu) -> Dropout(0.2)
- Dense(128, relu) -> Dropout(0.2)
- Dense(n_classes, softmax)

#### TensorFlow LSTM (`tensorflow_lstm`, optional)
Architecture:
- Input -> Reshape(1, n_features)
- LSTM(96) -> Dropout(0.25)
- Dense(64, relu) -> Dense(n_classes, softmax)

Important viva statement:
- here LSTM is used on reshaped tabular vector (single timestep), not long sequence-window time-series forecasting.

### 9.2 Unsupervised Model Set

#### Isolation Forest (`isolation_forest`)
- `n_estimators=300`
- `contamination=auto`

#### One-Class SVM (`one_class_svm`)
- `kernel=rbf`
- `nu=0.03`
- `gamma=scale`

#### Custom KMeans Anomaly (`kmeans`)
- wrapper class: `KMeansAnomalyModel`
- `n_clusters=11`, `distance_quantile=0.98`, `n_init=10`, `max_iter=300`

Decision rule:
- compute minimum centroid distance for each sample
- anomaly if distance > train quantile threshold

---

## 10. Inference Engine and Unknown Detection

Module: `src/inference.py`, function `run_inference()`.

### 10.1 Pipeline Steps
1. select artifact feature columns
2. numeric coercion
3. apply saved preprocessor
4. enforce dense 2D matrix
5. chunked prediction loop
6. decode labels (supervised)
7. compute unknown flags and prediction status

### 10.2 Chunked Runtime Control
- default `chunk_size=1024`
- `num_chunks = ceil(total_rows / chunk_size)`
- progress callback hooks every chunk

### 10.3 Supervised Unknown Policy
Inputs from artifact:
- `unknown_detector`
- `unknown_threshold`
- `confidence_threshold`
- `fallback_max_unknown_ratio` (default 0.95)

Logic:
- `score_unknown = score < unknown_threshold`
- `conf_unknown = confidence < confidence_threshold`
- primary unknown = `score_unknown AND conf_unknown`
- if unknown ratio too high (> fallback), fallback to safer rule

Legacy fallback case (no confidence threshold):
- if unknown ratio too high, dynamic threshold uses score quantile 0.05

### 10.4 Output Schema
For supervised:
- `predicted_label`, `confidence`, `unknown_score`, `is_unknown`, `prediction_status`

For unsupervised:
- predicted normal/anomaly label
- `is_unknown` based on anomaly flag (`pred == -1`)
- anomaly score in `unknown_score`

---

## 11. Health Index, Alert System, and Dashboard Behavior

### 11.1 App Branch Health Formula (`app.py`)
Function: `dashboard_health_index(df)`

Definitions:
- `normal_pct = mean(Predicted_Fault_Name in {Normal aliases})`
- `avg_conf = mean(confidence)` (fallback 0.5 if missing)
- `unknown_ratio = mean(is_unknown)`

Formula:
- `score = 0.45*normal_pct + 0.35*avg_conf + 0.20*(1 - unknown_ratio)`
- `health_index = clamp(score*100, 0, 100)`

### 11.2 Dashboard Branch Health Formula (`dashboard.py`)
Function: `pump_health_index(df)`

Definitions:
- `normal_pct = mean(Predicted_Label == 0)`
- `avg_conf = mean(Confidence)`
- `severity_score = 1 - (sum(fault_severity) / (len(df)*5))`

Formula:
- `health = (0.4*normal_pct + 0.3*avg_conf + 0.3*severity_score)*100`

### 11.3 Status Thresholds
Used in both branches:
- Excellent: >= 85
- Good: >= 70
- Fair: >= 50
- Critical: < 50

### 11.4 Alert Triggering
In app diagnostics panels:
- critical alert trigger when `health_idx <= 50.0`

Alert controls:
- `alert_mode_enabled` (master)
- `alert_visual_enabled`
- `alert_sound_enabled`

Dedup behavior:
- stores last event key (`_inline_alert_last_key` / dashboard equivalent)
- same event key not re-fired repeatedly

Audio behavior:
- plays `nl_alert.mp3` if available and sound enabled

Logging behavior:
- alert events written into activity logs with context payload

---

## 12. Dataset Registry, Artifacts, and Export

### 12.1 Dataset Registration (`src/storage.py`)
On register:
- creates dataset id `DS-xxxxx`
- determines version per base dataset name
- stores CSV in user uploads path
- updates `datasets.json`

### 12.2 Artifact Naming Pattern
Pattern from training code:
- `{dataset}__{scenario}__{model}__v{version}__{runid}.pkl`

Super training pattern:
- `{dataset}__super_combo__{algo}__{combo}__v{version}__{runid}.pkl`

### 12.3 Artifact Core Fields
Typical artifact stores:
- model metadata (name, group, version, id)
- feature columns and preprocessing objects
- trained model object
- metrics and fit health
- timestamps and scenario context
- optional unknown detector and thresholds

### 12.4 Model Registry (`src/model_registry.py`)
- loads artifacts
- merges dataset metadata
- computes registry dataframe for UI
- merges inference-run stats from JSONL
- sorts by creation time

### 12.5 Export Bundle (`export_model_bundle`)
Exports include:
- `metadata.json`
- `feature_columns.json`
- `preprocessor.pkl`
- optional `scaler.pkl`, `imputer.pkl`, `label_encoder.pkl`, `unknown_detector.pkl`
- model file (`model.pkl` or `model.keras`/`model.h5`)
- `full_artifact.pkl`
- final ZIP bundle

---

## 13. R&D Analytics and Data Analysis Studio

### 13.1 R&D Functions (`src/rnd_analysis.py`)
- time-like feature detection
- old-new feature standardization alignment
- label centroid computation
- distance/similarity matrices
- continuity assessment
- per-feature drift scoring
- label consistency check
- mismatch matrix generation

### 13.2 Key Drift Concepts
- centroid distance-based similarity: `exp(-distance)`
- mean shift in sigma units
- drift level thresholds:
  - high: shift >= 2.0 sigma
  - medium: shift >= 1.0 sigma
  - low: below 1.0 sigma

### 13.3 Label Continuity Interpretation
For each label:
- compare same-label old/new centroid distance
- compare with best-matching old pattern
- classify as `ok` or `needs_review`

### 13.4 Label Consistency Check
Given new sample:
- find nearest old centroid label
- if provided label differs from nearest centroid label -> mismatch
- mismatch rate summary used as deployment-risk signal

### 13.5 Data Analysis Studio Extra Metrics (`app.py`)

#### Dataset Similarity Score
`compute_dataset_similarity_score()` uses:
- mean gap (z-scaled)
- std gap (log ratio)
- correlation gap (upper triangle difference)

Distance formula:
- `distance = mean_gap + 0.50*std_gap + 0.35*corr_gap`

Similarity score:
- `similarity_score = 100 / (1 + distance)`

#### Cluster Purity Score
`cluster_purity_score(cluster_ids, labels)`:
- build crosstab cluster vs label
- purity = sum(max label count per cluster) / total samples

#### KMeans Auto-K Strategy
- search K range (2 to user-selected upper bound)
- compute silhouette per K
- choose best silhouette K unless manual override

---

## 14. Super Training: 63 Combination Engine

Module: `src/super_training.py`.

### 14.1 Why 63?
For 6 labels, number of non-empty subsets is:
- `2^6 - 1 = 63`

### 14.2 What It Trains
For each selected algorithm and each label combo:
- binary target: in-combo (1) vs out-combo (0)
- train/test split with stratification when possible
- fallback `DummyClassifier` when only one class exists

### 14.3 Metrics and Fit Health
Binary metrics per combo:
- accuracy, precision, recall, f1

Fit health rule:
- overfit_risk if gap > 0.15
- underfit_risk if test_f1 < 0.60
- else healthy

### 14.4 Super Artifact Fields
Includes:
- combo labels, combo key, combo size
- positive/negative class labels
- preprocessor + model + label encoder
- train/test metrics + timing + fit health

### 14.5 Evaluation of Super Models on New Input
`evaluate_super_models_on_input()`:
- validates feature compatibility
- runs inference
- computes positive ratio and avg confidence
- if ground truth available, computes accuracy/f1

---

## 15. Authentication, User Isolation, and Logging

### 15.1 Authentication (`src/auth.py`)
- signup access code: `Pumpdata@123`
- reset access code: `321@Datapump`
- password hashing: PBKDF2-HMAC SHA-256 with 120000 iterations
- per-user random salt via `secrets.token_hex(16)`

### 15.2 User Storage Isolation (`src/config.py`)
Per-user directories:
- datasets registry
- uploaded datasets
- artifacts
- model exports
- logs

User id sanitized to `[A-Za-z0-9_-]` safe token.

### 15.3 Activity Logging (`src/activity_logs.py`)
Stored as JSONL rows with fields:
- created_at, user_id, session_id
- category, action, status, summary
- target_type, target_name, details

This provides operational traceability and post-incident auditability.

---

## 16. Launch Modes, GUI vs Browser, and Environment

### 16.1 Conda Launcher (`Launch_GUI_App.bat`)
- finds `conda.exe` or `conda.bat`
- uses environment name `ml_env`
- executes:
  - `conda run -n ml_env python desktop_gui_launcher.py`
- pauses with readable error if launch fails

### 16.2 Desktop Launcher (`desktop_gui_launcher.py`)
- starts Streamlit locally (`127.0.0.1`)
- chooses available port (prefers 8501)
- waits up to 90 seconds for readiness
- opens pywebview window (`1400x900`, min `1000x700`)
- fallback to Edge/Chrome app mode window if pywebview GUI start fails

### 16.3 Browser Mode
Command:
- `conda run -n ml_env streamlit run app.py`

Expected:
- opens in browser tab
- useful for development and debugging

### 16.4 Why GUI Can Feel Faster/Slower
Performance depends on:
- plot complexity
- table size
- machine resources
- browser/webview rendering path

For small screens, 2-decimal formatting and compact layout reduce visual overload.

---

## 17. Download Semantics and File Locations

### 17.1 Streamlit Download Buttons
`st.download_button` triggers client-side browser/webview download flow.
Download location is controlled by browser/webview download settings.

### 17.2 Export Bundles
Model export ZIP files are generated server-side in user model export directory, then downloaded.

### 17.3 PNG Plot Downloads
Plot image export depends on `kaleido` backend when static image generation is required.

---

## 18. Core Formulas and Decision Rules (Quick Reference)

### 18.1 Classification Metrics
- Precision = `TP / (TP + FP)`
- Recall = `TP / (TP + FN)`
- F1 = `2 * Precision * Recall / (Precision + Recall)`
- Accuracy = `(TP + TN) / (TP + TN + FP + FN)`

### 18.2 Macro Metrics
- precision_macro = average class precision
- recall_macro = average class recall
- f1_macro = average class F1

### 18.3 Generalization Gap
- `gap = train_f1_macro - test_f1_macro`

### 18.4 Unknown Detection
- score threshold from train quantile `0.005`
- confidence threshold from train quantile `0.01`
- primary unknown rule: anomaly AND low confidence

### 18.5 App Health Formula
- `health = 100*(0.45*normal_pct + 0.35*avg_conf + 0.20*(1-unknown_ratio))`

### 18.6 Dashboard Health Formula
- `severity_score = 1 - severity_sum/(N*5)`
- `health = 100*(0.4*normal_pct + 0.3*avg_conf + 0.3*severity_score)`

### 18.7 Dataset Similarity Score
- `distance = mean_gap + 0.50*std_gap + 0.35*corr_gap`
- `similarity = 100/(1+distance)`

---

## 19. Limitations and Honest Technical Boundaries

- LSTM path here is tabular reshaped model, not long temporal sequence forecasting.
- Unknown thresholds are quantile-based heuristics and may need plant-specific tuning.
- Health index is engineered risk score, not first-principles physical model.
- Performance quality depends on label quality and class coverage.
- Optional model families depend on environment package availability.

## 20. Recommended Improvements (Strong Viva Ending)

- add true sequence window modeling (multistep LSTM/Transformer)
- integrate explainability (SHAP) at prediction and global level
- adaptive threshold recalibration under drift
- automated model monitoring and retraining trigger policies
- add unit/integration tests around artifact compatibility and alert correctness

---

## 21. Curated Viva Question Bank (50 High-Quality Questions)

### Q01. What is the core design philosophy of this project?
Answer:
- Separate UI orchestration from ML logic and persistence.
- Keep train and inference transformations identical via serialized preprocessors.
- Use measurable governance signals (gap, CV std, fit health, logs).
- Add operational safety layer (unknown detection + health alerts).

### Q02. Why is a fixed `Parameter-1..Parameter-19` schema important?
Answer:
- It enforces deterministic feature order and naming.
- It avoids train-inference feature mismatch and mapping ambiguity.
- It allows TXT and CSV sources to converge into one canonical contract.
- It simplifies artifact portability and cross-module compatibility.

### Q03. How do you parse raw TXT vibration logs into ML-ready rows?
Answer:
- Use regex and timestamp detection to identify each measurement block.
- Extract RMS, PP, Kurtosis and Peak frequency/magnitude pairs.
- Map extracted values to `Parameter-1..19` columns.
- Normalize time strings to a stable timestamp format.

### Q04. Why does the pipeline drop time-like columns before model fitting?
Answer:
- Raw timestamps can leak sequence order and produce spurious patterns.
- Many models need numeric stationary features, not raw datetime tokens.
- Time is kept for visualization, not used as direct predictor in current design.
- Heuristic detection prevents accidental use of date columns as features.

### Q05. Why median imputation instead of mean imputation?
Answer:
- Median is robust to outliers common in vibration data.
- Mean can shift strongly under spike/noise conditions.
- Median keeps preprocessing stable without needing complex robust estimators.

### Q06. Why is standardization mandatory in this app?
Answer:
- KNN, SVM, KMeans are distance-dependent.
- Neural models converge more reliably on scaled inputs.
- It improves comparability across different model families.

### Q07. Why use macro-F1 in model ranking?
Answer:
- Industrial faults are usually class-imbalanced.
- Accuracy can hide minority-class failure.
- Macro-F1 gives equal importance to each class.
- It aligns better with maintenance risk than plain accuracy.

### Q08. Explain the generalization gap used in artifacts.
Answer:
- `generalization_gap = train_f1_macro - test_f1_macro`.
- High positive gap indicates likely overfitting.
- Stored with artifact metadata for governance and selection.

### Q09. How does CV help reliability in this project?
Answer:
- Stratified K-fold estimates split sensitivity.
- `cv_f1_mean` indicates expected robustness.
- `cv_f1_std` indicates variance/instability.
- Fit health can be flagged as `unstable_cv`.

### Q10. What conditions trigger `overfit_risk` in supervised fit health?
Answer:
- `train_f1 - test_f1 > 0.12`.
- This threshold is coded in `_assess_fit_health()`.

### Q11. What conditions trigger `underfit_risk` in supervised fit health?
Answer:
- `test_f1 < 0.55`.
- This is used to flag weak class separation quality.

### Q12. What conditions trigger `unstable_cv`?
Answer:
- `cv_f1_std > 0.10`.
- Indicates high variability across CV folds.

### Q13. Why train an unknown detector in supervised mode?
Answer:
- Classifier confidence alone cannot reliably detect out-of-distribution points.
- Unknown detector models feature-space abnormality.
- Combined with confidence, it improves robustness.

### Q14. What is the exact unknown detector model and threshold rule?
Answer:
- Model: `IsolationForest(n_estimators=200, contamination=0.02)`.
- Score threshold: training score quantile `0.005`.
- Confidence threshold (if available): max-proba quantile `0.01`.

### Q15. Why combine anomaly score with confidence for unknown decision?
Answer:
- Anomaly-only can overfire on boundary noise.
- Confidence-only can misflag hard but valid samples.
- AND logic increases precision of unknown flagging.

### Q16. What fallback prevents degenerate all-unknown behavior?
Answer:
- `fallback_max_unknown_ratio` default 0.95.
- If unknown ratio exceeds this, fallback rule is applied.
- Legacy fallback may use dynamic score quantile `0.05`.

### Q17. How is unsupervised training evaluated without class labels in fit?
Answer:
- Model is trained on normal-only rows.
- Prediction is generated on full dataset.
- Evaluation uses binary truth: non-normal vs normal from labels.
- Metrics are still computed as macro classification scores.

### Q18. Why require at least 20 normal rows in unsupervised mode?
Answer:
- Too few normal rows produce unstable anomaly boundaries.
- Minimum sample support is needed for meaningful normal manifold estimation.

### Q19. How are unsupervised fit health states assigned?
Answer:
- `underfit_risk` if `f1_macro < 0.55`.
- `over_alerting_risk` if anomaly ratio > 0.70.
- `under_alerting_risk` if anomaly ratio < 0.005.
- else healthy.

### Q20. Why include multiple model families (tree, neural, unsupervised)?
Answer:
- Different algorithms capture different data geometry.
- No single model is globally best across all regimes.
- Comparative leaderboard enables evidence-based selection.

### Q21. What is special about TensorFlow integration here?
Answer:
- TensorFlow models are wrapped using Scikeras for sklearn-like training.
- They integrate into same pipeline and artifact flow.
- If dependencies missing, system degrades gracefully.

### Q22. Is LSTM used as true time-series sequence model here?
Answer:
- Not in classical sequence-window sense.
- Current implementation reshapes tabular vector into one timestep.
- It is a gated nonlinear model variant, not full temporal forecasting pipeline.

### Q23. How does the app compute health index (main branch)?
Answer:
- `health = 100*(0.45*normal_pct + 0.35*avg_conf + 0.20*(1-unknown_ratio))`.
- bounded to [0, 100] and rounded.

### Q24. How does the dashboard compute health index (operations branch)?
Answer:
- severity-aware formula:
- `severity_score = 1 - severity_sum/(N*5)`
- `health = 100*(0.4*normal_pct + 0.3*avg_conf + 0.3*severity_score)`.

### Q25. Why are there two health formulas?
Answer:
- Main app emphasizes unknown behavior from ML output.
- Operations dashboard emphasizes practical severity-weighted fault burden.
- Both share common status thresholds for user consistency.

### Q26. What triggers critical alert mode?
Answer:
- health condition around `<= 50` in key app panels.
- dashboard critical path also uses `< 50` checks in machine summaries.

### Q27. How do you avoid repeated alert flashing?
Answer:
- each alert carries an event key.
- last event key stored in session state.
- identical key is ignored to prevent spam.

### Q28. How is alert sound implemented technically?
Answer:
- reads `nl_alert.mp3`.
- encodes binary as base64.
- injects autoplay audio element in HTML block.
- pauses/cleans up after configured duration.

### Q29. How do you ensure artifacts are reproducible?
Answer:
- artifact stores model, preprocessor, encoder, metadata, metrics, thresholds.
- versioned naming with timestamp and incremented version.
- train-time schema and feature columns preserved.

### Q30. What fields are most important in artifact governance?
Answer:
- model_id, model_version, scenario, dataset_id/name.
- metrics + train_metrics + gap + cv stats + fit_health.
- feature_columns and ignored_time_columns.
- creation timestamp.

### Q31. How does model registry improve operations?
Answer:
- central searchable view of all artifacts.
- merges dataset metadata and inference run stats.
- supports model selection by evidence, not guess.

### Q32. How does model export work?
Answer:
- bundle includes metadata + schema + pipeline + model + full artifact snapshot.
- zipped for portability.
- TensorFlow models can export native `.keras`/`.h5` when available.

### Q33. Why keep `full_artifact.pkl` in export bundles?
Answer:
- guarantees full in-app reload compatibility.
- avoids missing companion object issues in partial exports.

### Q34. How is user isolation enforced?
Answer:
- per-user directories for uploads, registry, artifacts, exports, logs.
- user id sanitized before path generation.
- reduces cross-user overwrite/leakage risk.

### Q35. How are passwords secured?
Answer:
- PBKDF2-HMAC SHA-256 hashing.
- random per-user salt.
- hash iterations set to 120000.
- no plain password storage in data files.

### Q36. Why store logs in JSONL?
Answer:
- append-only writes are simple and resilient.
- each event is a self-contained JSON object.
- easy to parse into dataframe for short/detailed views.

### Q37. How do validation warnings help reliability?
Answer:
- they flag risky data quality before training/inference.
- examples: high NaN conversion, extra/missing columns, target sparsity.
- they reduce silent degradation.

### Q38. Explain drift detection in one technical paragraph.
Answer:
- old and new datasets are aligned on shared numeric features, standardized using old-data statistics, and compared using centroid distances, mean-shift sigma, and similarity matrices (`exp(-distance)`). High shift features and label continuity mismatches are extracted to quantify retraining risk.

### Q39. What does label continuity mean in R&D module?
Answer:
- whether old label centroid remains closest to same label in new data.
- if not, it indicates possible concept drift or relabeling inconsistency.

### Q40. How is dataset similarity score computed?
Answer:
- combine mean shift, std-shape gap, and correlation-structure gap into distance:
- `distance = mean_gap + 0.50*std_gap + 0.35*corr_gap`
- convert to bounded score:
- `similarity = 100/(1+distance)`.

### Q41. What is cluster purity and why is it used?
Answer:
- purity = fraction of samples assigned to majority label within each cluster.
- it measures alignment between unsupervised clusters and known labels.
- high purity indicates natural cluster-label consistency.

### Q42. Why use silhouette score for K selection?
Answer:
- silhouette captures separation vs cohesion.
- allows objective auto-selection of cluster count.
- avoids arbitrary fixed-K defaults.

### Q43. Explain super training in one line and one formula.
Answer:
- one line: it trains binary classifiers for every non-empty fault-label subset.
- formula: number of subsets for 6 labels is `2^6 - 1 = 63`.

### Q44. Why is `DummyClassifier` used in super training?
Answer:
- some combo splits can produce one-class training sets.
- normal classifiers may fail in that condition.
- dummy fallback maintains pipeline continuity and artifact output.

### Q45. How does launch script enforce environment correctness?
Answer:
- `Launch_GUI_App.bat` resolves conda path and runs launcher with `ml_env`.
- if launch fails, script prints explicit remediation commands.

### Q46. Why can browser mode and GUI mode behave differently?
Answer:
- GUI mode uses pywebview wrapper around local Streamlit server.
- browser mode depends directly on browser runtime and settings.
- rendering performance and download behavior can differ by host engine.

### Q47. Where do downloaded files go when user clicks download buttons?
Answer:
- Streamlit download goes to client-side default download directory.
- exact path is controlled by browser/webview download settings, not server code.

### Q48. What is the biggest operational risk if preprocessing differs between train and infer?
Answer:
- predictions become statistically invalid due to feature-distribution mismatch.
- this causes silent performance collapse.
- storing and reusing fitted preprocessors eliminates this class of error.

### Q49. If examiner asks "why not only use accuracy?" what is best answer?
Answer:
- because fault datasets are imbalanced.
- high accuracy can still miss rare but critical faults.
- macro precision/recall/F1 provide class-fair evaluation.

### Q50. Give a final 30-second technical defense.
Answer:
- This platform is a full local ML lifecycle for pump vibration diagnostics: canonical data normalization, validated training pipelines, versioned artifact governance, robust inference with hybrid unknown detection, and health-index driven operational alerting. It combines model performance with deployment safety, drift diagnostics, and reproducibility, which makes it suitable for practical industrial decision support.

---

## 22. 1-Day Viva Revision Plan (Practical)

### Morning (2.5 hours)
- read Sections 3, 4, 5, 6 carefully
- memorize all major formulas in Section 18
- practice Q01-Q20

### Afternoon (2.5 hours)
- study Sections 7-14 deeply
- trace one full example flow: upload -> train -> infer -> health -> alert -> export
- practice Q21-Q40

### Evening (2 hours)
- rehearse launch, environment, and deployment semantics
- practice Q41-Q50 aloud
- prepare concise 30-second and 2-minute defense scripts

### Last 20 Minutes Before Viva
- revise thresholds:
  - gap 0.12, CV std 0.10
  - unknown score q=0.005, confidence q=0.01
  - health critical around 50
- revise super-combo formula `2^6-1=63`
- revise why macro-F1 over accuracy

