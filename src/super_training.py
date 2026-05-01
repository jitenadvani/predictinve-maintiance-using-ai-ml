from __future__ import annotations

import itertools
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from collections.abc import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import get_user_artifacts_dir, get_user_data_dir
from .data_validation import validate_inference_dataframe
from .inference import run_inference
from .models import build_model_groups
from .txt_converter import parse_vibration_text, reorder_columns_19

TARGET_COLUMN = "Label"
DEFAULT_LABEL_MAP = {
    "0": "Normal_Mode",
    "1": "Seal Failure",
    "2": "Bearing",
    "3": "Shaft Misalignment",
    "4": "Unbalance_impeller",
    "5": "Cavitation",
}
SUPER_LABEL_SEQUENCE = [DEFAULT_LABEL_MAP[str(i)] for i in range(6)]


def _safe_token(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(text).strip()) or "item"


def map_label_name(value) -> str:
    try:
        key = str(int(float(value)))
    except Exception:
        key = str(value).strip()
    return DEFAULT_LABEL_MAP.get(key, str(value))


def map_label_code(value) -> str:
    normalized = str(value).strip()
    if normalized in DEFAULT_LABEL_MAP:
        return normalized
    for code, name in DEFAULT_LABEL_MAP.items():
        if str(name) == normalized:
            return code
    return "unknown"


def super_root_dir(user_id: str) -> Path:
    return get_user_data_dir(user_id) / "super_training"


def super_datasets_dir(user_id: str) -> Path:
    return super_root_dir(user_id) / "datasets"


def super_registry_file(user_id: str) -> Path:
    return super_root_dir(user_id) / "datasets_registry.json"


def super_artifacts_dir(user_id: str) -> Path:
    return get_user_artifacts_dir(user_id) / "super_training"


def ensure_super_training_dirs(user_id: str) -> None:
    for p in [super_root_dir(user_id), super_datasets_dir(user_id), super_artifacts_dir(user_id)]:
        p.mkdir(parents=True, exist_ok=True)
    reg_file = super_registry_file(user_id)
    if not reg_file.exists():
        reg_file.write_text("[]", encoding="utf-8")


def dataset_label(entry: dict[str, Any]) -> str:
    return (
        f"{entry.get('display_name', entry.get('name', 'dataset'))} "
        f"| rows={int(entry.get('rows', 0)):,} | {str(entry.get('registered_at', ''))[:19]}"
    )


def _load_super_dataset_registry(user_id: str) -> list[dict[str, Any]]:
    ensure_super_training_dirs(user_id)
    path = super_registry_file(user_id)
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, list):
            return rows
    except Exception:
        pass
    return []


def _save_super_dataset_registry(user_id: str, rows: list[dict[str, Any]]) -> None:
    ensure_super_training_dirs(user_id)
    super_registry_file(user_id).write_text(json.dumps(rows, indent=2), encoding="utf-8")


def list_super_datasets(user_id: str) -> list[dict[str, Any]]:
    rows = _load_super_dataset_registry(user_id)
    return sorted(rows, key=lambda r: str(r.get("registered_at", "")), reverse=True)


def register_super_dataset(user_id: str, name: str, source_name: str, df: pd.DataFrame) -> dict[str, Any]:
    ensure_super_training_dirs(user_id)
    rows = _load_super_dataset_registry(user_id)
    safe_name = _safe_token(name or "super_dataset")
    existing_versions = [int(r.get("version", 1)) for r in rows if str(r.get("base_name", "")) == safe_name]
    version = (max(existing_versions) + 1) if existing_versions else 1
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{safe_name}__v{version:03d}__{ts}.csv"
    file_path = super_datasets_dir(user_id) / file_name
    df.to_csv(file_path, index=False)
    dataset_id = f"SUPER-DS-{len(rows)+1:05d}"
    entry = {
        "dataset_id": dataset_id,
        "name": safe_name,
        "base_name": safe_name,
        "version": int(version),
        "display_name": f"{safe_name} v{version:03d}",
        "file_path": str(file_path),
        "source_filename": str(source_name),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "registered_at": datetime.now().isoformat(timespec="seconds"),
    }
    rows.append(entry)
    _save_super_dataset_registry(user_id, rows)
    return entry


def load_super_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def list_super_artifacts(user_id: str) -> list[Path]:
    ensure_super_training_dirs(user_id)
    artifacts = list(super_artifacts_dir(user_id).glob("*.pkl")) + list(super_artifacts_dir(user_id).glob("*.joblib"))
    return sorted(artifacts, key=lambda p: p.stat().st_mtime, reverse=True)


def delete_super_artifact(path: str | Path) -> None:
    Path(path).unlink()


def load_super_artifact(path: str | Path) -> dict[str, Any]:
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("Invalid super artifact format.")
    return artifact


def parse_super_input(uploaded, label_for_txt: str | None = None) -> tuple[pd.DataFrame, str]:
    ext = Path(str(uploaded.name)).suffix.lower()
    if ext == ".csv":
        return pd.read_csv(uploaded), str(uploaded.name)
    if ext == ".txt":
        txt_content = uploaded.getvalue().decode("utf-8", errors="ignore")
        parsed = parse_vibration_text(txt_content)
        if parsed.empty:
            raise ValueError("No valid rows parsed from TXT.")
        df = reorder_columns_19(parsed)
        if label_for_txt is not None:
            df[TARGET_COLUMN] = map_label_code(label_for_txt)
        return df, str(uploaded.name)
    raise ValueError("Unsupported file type. Use CSV or TXT.")


def _make_preprocessor(feature_columns: list[str], fit_df: pd.DataFrame) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    preprocessor = ColumnTransformer(transformers=[("num", numeric_pipeline, feature_columns)], remainder="drop")
    preprocessor.fit(fit_df[feature_columns].copy().apply(pd.to_numeric, errors="coerce"))
    return preprocessor


def _prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' not found.")
    work = df.copy()
    work[TARGET_COLUMN] = work[TARGET_COLUMN].apply(map_label_name)
    y = work[TARGET_COLUMN].astype(str).copy()
    X = work.drop(columns=[TARGET_COLUMN]).copy()
    ignored: list[str] = []
    for col in X.columns:
        sample = X[col].dropna().astype(str).head(200)
        parse_ratio = 0.0
        if not sample.empty:
            parse_ratio = float(pd.to_datetime(sample, errors="coerce").notna().mean())
        low_name = str(col).lower()
        if any(k in low_name for k in ["time", "date", "timestamp"]) and parse_ratio >= 0.3:
            ignored.append(col)
        elif parse_ratio >= 0.95:
            ignored.append(col)
    if ignored:
        X = X.drop(columns=ignored)
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _combo_key(combo_labels: tuple[str, ...] | list[str]) -> str:
    codes = [str(map_label_code(lbl)) for lbl in combo_labels]
    return "_".join(codes)


def _next_artifact_version(user_id: str, dataset_name: str, algo_name: str, combo_key: str) -> int:
    ensure_super_training_dirs(user_id)
    ds = _safe_token(dataset_name)
    alg = _safe_token(algo_name)
    combo = _safe_token(combo_key)
    versions: list[int] = []
    pattern = re.compile(rf"^{re.escape(ds)}__super_combo__{re.escape(alg)}__{re.escape(combo)}__v(\d+)")
    for p in super_artifacts_dir(user_id).glob(f"{ds}__super_combo__{alg}__{combo}__v*.pkl"):
        m = pattern.match(p.stem)
        if m:
            versions.append(int(m.group(1)))
    return (max(versions) + 1) if versions else 1


def train_super_combo_models(
    user_id: str,
    dataset_entry: dict[str, Any],
    train_df: pd.DataFrame,
    selected_algorithms: list[str],
    test_size: float,
    tf_epochs: int,
    tf_batch_size: int,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    ensure_super_training_dirs(user_id)
    groups = build_model_groups(random_state=42, tf_epochs=tf_epochs, tf_batch_size=tf_batch_size)
    algo_models: dict[str, tuple[str, object]] = {}
    if "xgboost" in selected_algorithms:
        if "xgboost" not in groups.get("supervised", {}):
            raise ValueError("XGBoost is not available in this environment.")
        algo_models["xgboost"] = ("supervised", groups["supervised"]["xgboost"])
    if "tensorflow_dense" in selected_algorithms:
        if "tensorflow_dense" not in groups.get("neural_network", {}):
            raise ValueError("TensorFlow Dense is not available in this environment.")
        algo_models["tensorflow_dense"] = ("neural_network", groups["neural_network"]["tensorflow_dense"])
    if not algo_models:
        raise ValueError("Select at least one algorithm.")

    X, y = _prepare_xy(train_df)
    feature_columns = X.columns.tolist()
    if not feature_columns:
        raise ValueError("No numeric feature columns available after preprocessing.")

    combos = [combo for r in range(1, len(SUPER_LABEL_SEQUENCE) + 1) for combo in itertools.combinations(SUPER_LABEL_SEQUENCE, r)]
    total_steps = len(combos) * len(algo_models)
    step = 0
    rows: list[dict[str, Any]] = []
    artifacts_path = super_artifacts_dir(user_id)

    for algo_name, (model_group, base_model) in algo_models.items():
        for combo in combos:
            step += 1
            combo_list = list(combo)
            combo_key = _combo_key(combo_list)
            if progress_callback is not None:
                progress_callback(step, total_steps, f"Training {algo_name} on combo [{', '.join(combo_list)}]")

            y_bin = y.isin(combo_list).astype(int).to_numpy()
            start = perf_counter()
            if np.unique(y_bin).size < 2:
                X_train = X.copy()
                X_test = X.copy()
                y_train = y_bin
                y_test = y_bin
                preprocessor = _make_preprocessor(feature_columns, X_train)
                X_train_p = preprocessor.transform(X_train)
                X_test_p = preprocessor.transform(X_test)
                model = DummyClassifier(strategy="constant", constant=int(y_bin[0]) if len(y_bin) else 0)
                model.fit(X_train_p, y_train)
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y_bin,
                    test_size=float(test_size),
                    random_state=42,
                    stratify=y_bin,
                )
                preprocessor = _make_preprocessor(feature_columns, X_train)
                X_train_p = preprocessor.transform(X_train)
                X_test_p = preprocessor.transform(X_test)
                model = clone(base_model)
                model.fit(X_train_p, y_train)

            train_pred = model.predict(X_train_p)
            test_pred = model.predict(X_test_p)
            train_metrics = _binary_metrics(y_train, train_pred)
            test_metrics = _binary_metrics(y_test, test_pred)
            fit_seconds = float(perf_counter() - start)
            gap = float(train_metrics["f1"] - test_metrics["f1"])
            fit_health = "healthy"
            if gap > 0.15:
                fit_health = "overfit_risk"
            elif test_metrics["f1"] < 0.60:
                fit_health = "underfit_risk"

            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            dataset_name = str(dataset_entry.get("display_name", dataset_entry.get("name", "super_dataset")))
            version = _next_artifact_version(user_id, dataset_name, algo_name, combo_key)
            ds_token = _safe_token(dataset_name)
            artifact_name = f"{ds_token}__super_combo__{_safe_token(algo_name)}__{combo_key}__v{version:03d}__{run_id}.pkl"
            artifact_path = artifacts_path / artifact_name

            encoder = LabelEncoder()
            encoder.classes_ = np.array(["out_combo", "in_combo"], dtype=object)
            artifact = {
                "type": "supervised",
                "super_training": True,
                "dataset_name": dataset_name,
                "dataset_id": dataset_entry.get("dataset_id"),
                "scenario": "super_combo_training",
                "model_name": algo_name,
                "model_group": model_group,
                "model_version": int(version),
                "model_id": f"SUPER-{_safe_token(algo_name).upper()}-{combo_key}-V{version:03d}-{run_id}",
                "target_column": TARGET_COLUMN,
                "feature_columns": feature_columns,
                "preprocessor": preprocessor,
                "label_encoder": encoder,
                "model": model,
                "combo_labels": combo_list,
                "combo_size": int(len(combo_list)),
                "combo_key": combo_key,
                "positive_class_label": "in_combo",
                "negative_class_label": "out_combo",
                "metrics": {
                    "accuracy": float(test_metrics["accuracy"]),
                    "precision_macro": float(test_metrics["precision"]),
                    "recall_macro": float(test_metrics["recall"]),
                    "f1_macro": float(test_metrics["f1"]),
                },
                "train_metrics": {
                    "accuracy": float(train_metrics["accuracy"]),
                    "precision_macro": float(train_metrics["precision"]),
                    "recall_macro": float(train_metrics["recall"]),
                    "f1_macro": float(train_metrics["f1"]),
                },
                "generalization_gap": gap,
                "fit_health": fit_health,
                "fit_seconds": fit_seconds,
                "total_seconds": fit_seconds,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            joblib.dump(artifact, artifact_path)

            rows.append(
                {
                    "algorithm": algo_name,
                    "model_name": algo_name,
                    "model_group": model_group,
                    "combo_size": int(len(combo_list)),
                    "combo_key": combo_key,
                    "combo_labels": ", ".join(combo_list),
                    "accuracy": float(test_metrics["accuracy"]),
                    "precision": float(test_metrics["precision"]),
                    "recall": float(test_metrics["recall"]),
                    "f1_macro": float(test_metrics["f1"]),
                    "train_f1_macro": float(train_metrics["f1"]),
                    "generalization_gap": gap,
                    "fit_health": fit_health,
                    "fit_seconds": fit_seconds,
                    "artifact_path": str(artifact_path),
                    "model_id": artifact["model_id"],
                }
            )

    board = pd.DataFrame(rows)
    if board.empty:
        return board
    return board.sort_values(by=["accuracy", "f1_macro"], ascending=False).reset_index(drop=True)


def build_super_registry(user_id: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for p in list_super_artifacts(user_id):
        try:
            artifact = joblib.load(p)
        except Exception:
            continue
        if not isinstance(artifact, dict):
            continue
        if not bool(artifact.get("super_training", False)):
            continue
        metrics = artifact.get("metrics", {})
        rows.append(
            {
                "artifact_path": str(p),
                "artifact_file": p.name,
                "model_id": artifact.get("model_id", p.stem),
                "dataset_name": artifact.get("dataset_name", "unknown"),
                "model_name": artifact.get("model_name", "unknown"),
                "combo_labels": ", ".join(artifact.get("combo_labels", [])),
                "combo_size": int(artifact.get("combo_size", 0)),
                "accuracy": float(metrics.get("accuracy", 0.0)),
                "f1_macro": float(metrics.get("f1_macro", 0.0)),
                "fit_health": artifact.get("fit_health", "unknown"),
                "created_at": artifact.get("created_at", ""),
                "created_at_dt": pd.to_datetime(artifact.get("created_at", ""), errors="coerce"),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by="created_at_dt", ascending=False, na_position="last").reset_index(drop=True)


def evaluate_super_models_on_input(
    user_id: str,
    input_df: pd.DataFrame,
    selected_algorithms: list[str],
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    registry = build_super_registry(user_id)
    if registry.empty:
        return pd.DataFrame()
    selected = registry[registry["model_name"].isin(selected_algorithms)].copy() if selected_algorithms else registry.copy()
    if selected.empty:
        return pd.DataFrame()

    eval_rows: list[dict[str, Any]] = []
    has_truth = TARGET_COLUMN in input_df.columns
    truth_label = input_df[TARGET_COLUMN].apply(map_label_name) if has_truth else None
    total = len(selected)
    for i, row in selected.iterrows():
        cur = len(eval_rows) + 1
        if progress_callback is not None:
            progress_callback(cur, total, f"Evaluating {row['model_id']}")
        try:
            artifact = load_super_artifact(row["artifact_path"])
            validation = validate_inference_dataframe(input_df, artifact.get("feature_columns", []))
            if not validation.is_valid:
                eval_rows.append(
                    {
                        "model_id": row["model_id"],
                        "algorithm": row["model_name"],
                        "combo_labels": row["combo_labels"],
                        "combo_size": row["combo_size"],
                        "accuracy": np.nan,
                        "f1": np.nan,
                        "avg_confidence": np.nan,
                        "positive_ratio": np.nan,
                        "status": "validation_error",
                    }
                )
                continue

            pred = run_inference(artifact, input_df, progress_callback=None, chunk_size=2048)
            pred_label = pred.get("predicted_label", pd.Series(dtype=object)).astype(str)
            pos_label = str(artifact.get("positive_class_label", "in_combo"))
            pred_bin = (pred_label == pos_label).astype(int).to_numpy()
            conf_series = pd.to_numeric(pred.get("confidence", np.nan), errors="coerce")
            avg_conf = float(conf_series.mean()) if conf_series.notna().any() else np.nan
            pos_ratio = float(np.mean(pred_bin)) if len(pred_bin) else np.nan

            if has_truth and truth_label is not None:
                combo_labels = set(artifact.get("combo_labels", []))
                y_true = truth_label.isin(combo_labels).astype(int).to_numpy()
                acc = float(accuracy_score(y_true, pred_bin))
                f1v = float(f1_score(y_true, pred_bin, zero_division=0))
            else:
                acc = np.nan
                f1v = np.nan

            eval_rows.append(
                {
                    "model_id": row["model_id"],
                    "algorithm": row["model_name"],
                    "combo_labels": row["combo_labels"],
                    "combo_size": row["combo_size"],
                    "accuracy": acc,
                    "f1": f1v,
                    "avg_confidence": avg_conf,
                    "positive_ratio": pos_ratio,
                    "status": "ok",
                }
            )
        except Exception:
            eval_rows.append(
                {
                    "model_id": row["model_id"],
                    "algorithm": row["model_name"],
                    "combo_labels": row["combo_labels"],
                    "combo_size": row["combo_size"],
                    "accuracy": np.nan,
                    "f1": np.nan,
                    "avg_confidence": np.nan,
                    "positive_ratio": np.nan,
                    "status": "error",
                }
            )

    result = pd.DataFrame(eval_rows)
    if result.empty:
        return result
    if result["accuracy"].notna().any():
        return result.sort_values(by=["accuracy", "f1"], ascending=False, na_position="last").reset_index(drop=True)
    return result.sort_values(by=["avg_confidence"], ascending=False, na_position="last").reset_index(drop=True)
