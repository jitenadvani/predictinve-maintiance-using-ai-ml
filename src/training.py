from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from pathlib import Path
from typing import Any
from collections.abc import Callable
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import ensure_user_directories, get_user_artifacts_dir
from .models import build_trainable_models, build_unsupervised_model


@dataclass
class TrainingConfig:
    dataset_name: str
    dataset_id: str | None
    target_column: str
    scenario: str
    normal_label: str | None
    selected_models: list[str]
    test_size: float = 0.2
    random_state: int = 42
    run_cross_validation: bool = True
    cv_folds: int = 5
    tf_epochs: int = 40
    tf_batch_size: int = 64
    model_params: dict[str, dict[str, Any]] | None = None
    unsupervised_params: dict[str, Any] | None = None
    unsupervised_model: str = "isolation_forest"


def _make_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    return ColumnTransformer(transformers=[("num", numeric_pipeline, feature_columns)], remainder="drop")


def _prepare_xy(df: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    y = df[target_column].copy()
    X = df.drop(columns=[target_column]).copy()
    ignored_time_columns: list[str] = []
    for col in X.columns:
        name_hint = str(col).lower()
        sample = X[col].dropna().astype(str).head(200)
        parse_ratio = 0.0
        if not sample.empty:
            parsed = pd.to_datetime(sample, errors="coerce")
            parse_ratio = float(parsed.notna().mean())
        if any(k in name_hint for k in ["time", "date", "timestamp"]) and parse_ratio >= 0.3:
            ignored_time_columns.append(col)
        elif parse_ratio >= 0.95:
            ignored_time_columns.append(col)
    if ignored_time_columns:
        X = X.drop(columns=ignored_time_columns)
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y, ignored_time_columns


def _score_classification(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _fit_unknown_detector(X_train_processed: np.ndarray, random_state: int) -> tuple[IsolationForest, float]:
    detector = IsolationForest(n_estimators=200, contamination=0.02, random_state=random_state)
    detector.fit(X_train_processed)
    scores = detector.score_samples(X_train_processed)
    threshold = float(np.quantile(scores, 0.005))
    return detector, threshold


def _safe_token(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(text).strip())


def _next_artifact_version(user_id: str, dataset_name: str, scenario: str, model_name: str) -> int:
    ensure_user_directories(user_id)
    artifacts_dir = get_user_artifacts_dir(user_id)
    ds = _safe_token(dataset_name)
    sc = _safe_token(scenario)
    mn = _safe_token(model_name)
    pattern = re.compile(rf"^{re.escape(ds)}__{re.escape(sc)}__{re.escape(mn)}__v(\d+)")
    versions: list[int] = []
    for p in artifacts_dir.glob(f"{ds}__{sc}__{mn}__v*.*"):
        m = pattern.match(p.stem)
        if m:
            versions.append(int(m.group(1)))
    return (max(versions) + 1) if versions else 1


def _compute_cv_scores(
    X: pd.DataFrame,
    y: np.ndarray,
    feature_columns: list[str],
    model: Any,
    cv_folds: int,
    random_state: int,
    progress_callback: Callable[[str], None] | None,
    model_name: str,
) -> tuple[float | None, float | None, int]:
    min_class_count = int(pd.Series(y).value_counts().min())
    folds = min(max(cv_folds, 2), min_class_count)
    if folds < 2:
        return None, None, 0

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        if progress_callback is not None:
            progress_callback(f"CV fold {fold_idx}/{folds} for {model_name}")
        fold_preprocessor = _make_preprocessor(feature_columns)
        X_tr = fold_preprocessor.fit_transform(X.iloc[tr_idx])
        X_va = fold_preprocessor.transform(X.iloc[va_idx])
        fold_model = clone(model)
        fold_model.fit(X_tr, y[tr_idx])
        pred = fold_model.predict(X_va)
        scores.append(float(f1_score(y[va_idx], pred, average="macro", zero_division=0)))

    return float(np.mean(scores)), float(np.std(scores)), folds


def _assess_fit_health(train_f1: float, test_f1: float, cv_std: float | None) -> str:
    gap = train_f1 - test_f1
    if gap > 0.12:
        return "overfit_risk"
    if test_f1 < 0.55:
        return "underfit_risk"
    if cv_std is not None and cv_std > 0.10:
        return "unstable_cv"
    return "healthy"


def _assess_unsupervised_fit_health(f1_macro: float, anomaly_ratio: float) -> str:
    if f1_macro < 0.55:
        return "underfit_risk"
    if anomaly_ratio > 0.70:
        return "over_alerting_risk"
    if anomaly_ratio < 0.005:
        return "under_alerting_risk"
    return "healthy"


def train_supervised(
    df: pd.DataFrame,
    config: TrainingConfig,
    user_id: str,
    progress_callback: Callable[[str], None] | None = None,
    progress_context: str = "",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    ensure_user_directories(user_id)
    artifacts_dir = get_user_artifacts_dir(user_id)
    X, y_raw, ignored_time_columns = _prepare_xy(df, config.target_column)
    feature_columns = X.columns.tolist()
    total_rows = int(len(X))
    feature_count = int(len(feature_columns))
    ignored_time_column_count = int(len(ignored_time_columns))

    preprocessor = _make_preprocessor(feature_columns)
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X,
        y_raw,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y_raw,
    )

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train_raw.astype(str))
    y_test = encoder.transform(y_test_raw.astype(str))
    train_rows = int(len(X_train))
    test_rows = int(len(X_test))

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    unknown_detector, unknown_threshold = _fit_unknown_detector(X_train_processed, config.random_state)

    all_models = build_trainable_models(
        random_state=config.random_state,
        tf_epochs=config.tf_epochs,
        tf_batch_size=config.tf_batch_size,
        custom_params=config.model_params,
    )
    selected = {k: v for k, v in all_models.items() if k in config.selected_models}
    if not selected:
        raise ValueError(
            "No selectable supervised models are available. "
            "Install dependencies or choose another model set."
        )

    rows: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    y_all_encoded = LabelEncoder().fit_transform(y_raw.astype(str))

    for model_name, model_tuple in selected.items():
        model_start = perf_counter()
        model_group, model = model_tuple
        if progress_callback is not None:
            ctx = f" ({progress_context})" if progress_context else ""
            progress_callback(f"Training {model_name}{ctx}")
        model.fit(X_train_processed, y_train)
        fit_seconds = float(perf_counter() - model_start)

        preds = model.predict(X_test_processed)
        train_preds = model.predict(X_train_processed)
        metrics = _score_classification(y_test, preds)
        train_metrics = _score_classification(y_train, train_preds)
        generalization_gap = float(train_metrics["f1_macro"] - metrics["f1_macro"])

        cv_mean: float | None = None
        cv_std: float | None = None
        cv_used_folds = 0
        if config.run_cross_validation:
            cv_mean, cv_std, cv_used_folds = _compute_cv_scores(
                X=X,
                y=y_all_encoded,
                feature_columns=feature_columns,
                model=model,
                cv_folds=config.cv_folds,
                random_state=config.random_state,
                progress_callback=progress_callback,
                model_name=model_name,
            )
        fit_health = _assess_fit_health(train_metrics["f1_macro"], metrics["f1_macro"], cv_std)

        train_conf_threshold: float | None = None
        if hasattr(model, "predict_proba"):
            train_proba = model.predict_proba(X_train_processed)
            train_conf = np.max(train_proba, axis=1)
            train_conf_threshold = float(np.quantile(train_conf, 0.01))

        report = classification_report(
            y_test,
            preds,
            target_names=encoder.classes_.tolist(),
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, preds).tolist()
        total_seconds = float(perf_counter() - model_start)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        version = _next_artifact_version(user_id, config.dataset_name, config.scenario, model_name)
        ds = _safe_token(config.dataset_name)
        sc = _safe_token(config.scenario)
        mn = _safe_token(model_name)
        artifact_name = f"{ds}__{sc}__{mn}__v{version:03d}__{run_id}.pkl"
        artifact_path = artifacts_dir / artifact_name

        artifact = {
            "type": "supervised",
            "dataset_name": config.dataset_name,
            "dataset_id": config.dataset_id,
            "scenario": config.scenario,
            "model_version": version,
            "model_id": f"{mn.upper()}-V{version:03d}-{run_id}",
            "target_column": config.target_column,
            "total_rows": total_rows,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "dropped_rows": 0,
            "feature_count": feature_count,
            "ignored_time_column_count": ignored_time_column_count,
            "feature_columns": feature_columns,
            "ignored_time_columns": ignored_time_columns,
            "label_classes": encoder.classes_.tolist(),
            "model_name": model_name,
            "model_group": model_group,
            "preprocessor": preprocessor,
            "label_encoder": encoder,
            "model": model,
            "unknown_detector": unknown_detector,
            "unknown_threshold": unknown_threshold,
            "confidence_threshold": train_conf_threshold,
            "unknown_policy": {
                "method": "hybrid_anomaly_confidence",
                "score_threshold": unknown_threshold,
                "confidence_threshold": train_conf_threshold,
                "fallback_max_unknown_ratio": 0.95,
            },
            "metrics": metrics,
            "train_metrics": train_metrics,
            "generalization_gap": generalization_gap,
            "cv_f1_mean": cv_mean,
            "cv_f1_std": cv_std,
            "cv_folds_used": cv_used_folds,
            "fit_health": fit_health,
            "fit_seconds": fit_seconds,
            "total_seconds": total_seconds,
            "classification_report": report,
            "confusion_matrix": cm,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        joblib.dump(artifact, artifact_path)

        row = {
            "model_name": model_name,
            "model_group": model_group,
            "model_version": version,
            "model_id": f"{mn.upper()}-V{version:03d}-{run_id}",
            "artifact_path": str(artifact_path),
            "total_rows": total_rows,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "dropped_rows": 0,
            "feature_count": feature_count,
            "ignored_time_column_count": ignored_time_column_count,
            "train_f1_macro": train_metrics["f1_macro"],
            "generalization_gap": generalization_gap,
            "cv_f1_mean": cv_mean,
            "cv_f1_std": cv_std,
            "cv_folds_used": cv_used_folds,
            "fit_health": fit_health,
            "fit_seconds": fit_seconds,
            "total_seconds": total_seconds,
            **metrics,
        }
        rows.append(row)
        artifacts.append(artifact)

    leaderboard = pd.DataFrame(rows).sort_values(by="f1_macro", ascending=False).reset_index(drop=True)
    return leaderboard, artifacts


def train_unsupervised(
    df: pd.DataFrame,
    config: TrainingConfig,
    user_id: str,
    progress_callback: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    ensure_user_directories(user_id)
    artifacts_dir = get_user_artifacts_dir(user_id)
    X, y, ignored_time_columns = _prepare_xy(df, config.target_column)
    feature_columns = X.columns.tolist()
    total_rows = int(len(X))
    feature_count = int(len(feature_columns))
    ignored_time_column_count = int(len(ignored_time_columns))

    if config.normal_label is None:
        raise ValueError("normal_label is required for unsupervised scenario.")

    normal_mask = y.astype(str) == config.normal_label
    if normal_mask.sum() < 20:
        raise ValueError("Need at least 20 normal rows for unsupervised training.")

    train_frame = X.loc[normal_mask]
    preprocessor = _make_preprocessor(feature_columns)
    X_train = preprocessor.fit_transform(train_frame)

    model_start = perf_counter()
    unsupervised_model = str(config.unsupervised_model or "isolation_forest")
    model = build_unsupervised_model(
        model_name=unsupervised_model,
        random_state=config.random_state,
        custom_params=config.unsupervised_params,
    )
    if progress_callback is not None:
        progress_callback(f"Training {unsupervised_model} (unsupervised)")
    model.fit(X_train)
    fit_seconds = float(perf_counter() - model_start)

    X_all = preprocessor.transform(X)
    pred = model.predict(X_all)
    anomaly_flag = (pred == -1).astype(int)
    y_binary = (y.astype(str) != config.normal_label).astype(int)
    anomaly_ratio = float(anomaly_flag.mean()) if len(anomaly_flag) else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_binary, anomaly_flag)),
        "f1_macro": float(f1_score(y_binary, anomaly_flag, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_binary, anomaly_flag, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_binary, anomaly_flag, average="macro", zero_division=0)),
    }
    fit_health = _assess_unsupervised_fit_health(metrics["f1_macro"], anomaly_ratio)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = _next_artifact_version(user_id, config.dataset_name, config.scenario, unsupervised_model)
    ds = _safe_token(config.dataset_name)
    sc = _safe_token(config.scenario)
    artifact_name = f"{ds}__{sc}__{_safe_token(unsupervised_model)}__v{version:03d}__{run_id}.pkl"
    artifact_path = artifacts_dir / artifact_name
    model_token = _safe_token(unsupervised_model).upper()
    artifact = {
        "type": "unsupervised",
        "dataset_name": config.dataset_name,
        "dataset_id": config.dataset_id,
        "scenario": config.scenario,
        "model_version": version,
        "model_id": f"{model_token}-V{version:03d}-{run_id}",
        "target_column": config.target_column,
        "total_rows": total_rows,
        "train_rows": int(len(train_frame)),
        "test_rows": total_rows,
        "dropped_rows": 0,
        "feature_count": feature_count,
        "ignored_time_column_count": ignored_time_column_count,
        "feature_columns": feature_columns,
        "ignored_time_columns": ignored_time_columns,
        "normal_label": config.normal_label,
        "model_name": unsupervised_model,
        "model_group": "unsupervised",
        "preprocessor": preprocessor,
        "model": model,
        "metrics": metrics,
        "predicted_anomaly_ratio": anomaly_ratio,
        "fit_health": fit_health,
        "fit_seconds": fit_seconds,
        "total_seconds": fit_seconds,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(artifact, artifact_path)

    row = {
        "model_name": unsupervised_model,
        "model_group": "unsupervised",
        "model_version": version,
        "model_id": f"{model_token}-V{version:03d}-{run_id}",
        "artifact_path": str(artifact_path),
        "total_rows": total_rows,
        "train_rows": int(len(train_frame)),
        "test_rows": total_rows,
        "dropped_rows": 0,
        "feature_count": feature_count,
        "ignored_time_column_count": ignored_time_column_count,
        "predicted_anomaly_ratio": anomaly_ratio,
        "fit_health": fit_health,
        "fit_seconds": fit_seconds,
        "total_seconds": fit_seconds,
        **metrics,
    }
    return pd.DataFrame([row])


def list_artifacts(user_id: str) -> list[Path]:
    ensure_user_directories(user_id)
    artifacts_dir = get_user_artifacts_dir(user_id)
    all_paths = list(artifacts_dir.glob("*.pkl")) + list(artifacts_dir.glob("*.joblib"))
    return sorted(all_paths, key=lambda p: p.stat().st_mtime, reverse=True)


def load_artifact(path: str | Path) -> dict[str, Any]:
    return joblib.load(path)


def rename_artifact_display_name(path: str | Path, new_name: str) -> tuple[bool, str]:
    artifact_path = Path(path)
    if not artifact_path.exists():
        return False, "Artifact file not found."

    clean_name = str(new_name).strip()
    if not clean_name:
        return False, "Model display name cannot be empty."

    artifact = joblib.load(artifact_path)
    artifact["custom_name"] = clean_name
    joblib.dump(artifact, artifact_path)
    return True, f"Model renamed to '{clean_name}'."


def delete_artifact(path: str | Path) -> tuple[bool, str]:
    artifact_path = Path(path)
    if not artifact_path.exists():
        return False, "Artifact file not found."
    artifact_path.unlink()
    return True, f"Deleted artifact: {artifact_path.name}"
