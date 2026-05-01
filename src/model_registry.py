from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from collections.abc import Callable

import joblib
import pandas as pd

from .config import ensure_user_directories, get_user_inference_log_file, get_user_model_exports_dir


def pretty_model_family(model_name: str, model_group: str | None, artifact_type: str) -> str:
    if model_name.startswith("tensorflow_"):
        return "tensorflow"
    if artifact_type == "unsupervised":
        return "unsupervised"
    if model_group == "neural_network":
        return "neural_network"
    return "supervised"


def primary_export_extension(model_name: str) -> str:
    if model_name.startswith("tensorflow_"):
        return ".keras/.h5"
    return ".pkl"


def log_inference_run(artifact_path: str, total_rows: int, unknown_ratio: float, user_id: str) -> None:
    ensure_user_directories(user_id)
    inference_log_file = get_user_inference_log_file(user_id)
    row = {
        "artifact_path": str(Path(artifact_path).resolve()),
        "total_rows": int(total_rows),
        "unknown_ratio": float(unknown_ratio),
        "unseen_pass_rate": float(1.0 - unknown_ratio),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with inference_log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _load_inference_stats(user_id: str) -> pd.DataFrame:
    ensure_user_directories(user_id)
    inference_log_file = get_user_inference_log_file(user_id)
    if not inference_log_file.exists():
        return pd.DataFrame(columns=["artifact_path", "unseen_pass_rate", "inference_runs"])

    rows: list[dict[str, Any]] = []
    with inference_log_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    if not rows:
        return pd.DataFrame(columns=["artifact_path", "unseen_pass_rate", "inference_runs"])

    df = pd.DataFrame(rows)
    agg = (
        df.groupby("artifact_path", as_index=False)
        .agg(unseen_pass_rate=("unseen_pass_rate", "mean"), inference_runs=("artifact_path", "count"))
        .reset_index(drop=True)
    )
    return agg


def build_model_registry(records: list[Path], dataset_entries: list[dict[str, Any]], user_id: str) -> pd.DataFrame:
    dataset_rows_map: dict[str, int] = {}
    dataset_display_map_by_id: dict[str, str] = {}
    dataset_rows_map_by_id: dict[str, int] = {}
    for d in dataset_entries:
        rows = int(d.get("rows", 0))
        dataset_id = str(d.get("dataset_id", "")).strip()
        name_key = d.get("name")
        base_key = d.get("base_name")
        display_key = d.get("display_name")
        if name_key:
            dataset_rows_map[name_key] = max(rows, dataset_rows_map.get(name_key, 0))
        if base_key:
            dataset_rows_map[base_key] = max(rows, dataset_rows_map.get(base_key, 0))
        if display_key:
            dataset_rows_map[display_key] = max(rows, dataset_rows_map.get(display_key, 0))
        if dataset_id:
            display_value = str(display_key or name_key or base_key or dataset_id)
            dataset_display_map_by_id[dataset_id] = display_value
            dataset_rows_map_by_id[dataset_id] = max(rows, dataset_rows_map_by_id.get(dataset_id, 0))

    rows: list[dict[str, Any]] = []
    for path in records:
        try:
            artifact = joblib.load(path)
        except Exception:
            continue
        if not isinstance(artifact, dict):
            continue

        metrics = artifact.get("metrics", {})
        dataset_name_raw = str(artifact.get("dataset_name", "unknown"))
        artifact_dataset_id = str(artifact.get("dataset_id", "")).strip()
        dataset_name = dataset_display_map_by_id.get(artifact_dataset_id, dataset_name_raw)
        dataset_rows = (
            int(dataset_rows_map_by_id[artifact_dataset_id])
            if artifact_dataset_id in dataset_rows_map_by_id
            else int(dataset_rows_map.get(dataset_name, dataset_rows_map.get(dataset_name_raw, 0)))
        )
        model_name = artifact.get("model_name", "unknown")
        model_group = artifact.get("model_group")
        artifact_type = artifact.get("type", "supervised")

        rows.append(
            {
                "artifact_path": str(path.resolve()),
                "artifact_file": path.name,
                "dataset_id": artifact_dataset_id if artifact_dataset_id else pd.NA,
                "dataset_name": dataset_name,
                "dataset_rows": dataset_rows,
                "scenario": artifact.get("scenario", ""),
                "model_name": model_name,
                "custom_name": artifact.get("custom_name"),
                "model_id": artifact.get("model_id", path.stem),
                "model_version": int(artifact.get("model_version", 1)),
                "model_group": model_group if model_group else artifact_type,
                "model_family": pretty_model_family(model_name, model_group, artifact_type),
                "primary_export_extension": primary_export_extension(model_name),
                "accuracy": float(metrics.get("accuracy", 0.0)),
                "precision_macro": float(metrics.get("precision_macro", 0.0)),
                "recall_macro": float(metrics.get("recall_macro", 0.0)),
                "f1_macro": float(metrics.get("f1_macro", 0.0)),
                "train_f1_macro": float(artifact.get("train_metrics", {}).get("f1_macro", 0.0)),
                "generalization_gap": float(artifact.get("generalization_gap", 0.0)),
                "cv_f1_mean": artifact.get("cv_f1_mean"),
                "cv_f1_std": artifact.get("cv_f1_std"),
                "cv_folds_used": int(artifact.get("cv_folds_used", 0)),
                "fit_health": artifact.get("fit_health", "unknown"),
                "fit_seconds": float(artifact.get("fit_seconds", 0.0)),
                "total_seconds": float(artifact.get("total_seconds", 0.0)),
                "created_at": artifact.get("created_at", datetime.now().isoformat(timespec="seconds")),
                "model_source": "imported" if bool(artifact.get("imported_model", False)) else "trained",
                "imported_at": artifact.get("imported_at"),
                "imported_by": artifact.get("imported_by"),
                "import_source_file": artifact.get("import_source_file"),
            }
        )

    registry_df = pd.DataFrame(rows)
    if registry_df.empty:
        return registry_df

    stats = _load_inference_stats(user_id)
    if not stats.empty:
        registry_df = registry_df.merge(stats, how="left", on="artifact_path")
    else:
        registry_df["unseen_pass_rate"] = pd.NA
        registry_df["inference_runs"] = 0

    registry_df["created_at_dt"] = pd.to_datetime(registry_df["created_at"], errors="coerce")
    registry_df = registry_df.sort_values(by="created_at_dt", ascending=False).reset_index(drop=True)
    return registry_df


def export_model_bundle(
    artifact_path: str | Path,
    user_id: str,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Path:
    ensure_user_directories(user_id)
    export_dir = get_user_model_exports_dir(user_id)
    artifact_path = Path(artifact_path)
    total_steps = 6
    step = 0

    def tick(message: str) -> None:
        nonlocal step
        step += 1
        if progress_callback is not None:
            progress_callback(step, total_steps, message)

    artifact = joblib.load(artifact_path)
    tick("Loaded model artifact")
    stem = artifact_path.stem
    bundle_dir = export_dir / f"{stem}_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Common metadata files.
    metadata = {
        "dataset_name": artifact.get("dataset_name"),
        "scenario": artifact.get("scenario"),
        "model_name": artifact.get("model_name"),
        "model_id": artifact.get("model_id"),
        "model_version": artifact.get("model_version"),
        "model_group": artifact.get("model_group", artifact.get("type")),
        "type": artifact.get("type"),
        "metrics": artifact.get("metrics"),
        "created_at": artifact.get("created_at"),
        "source_artifact": str(artifact_path.resolve()),
    }
    (bundle_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (bundle_dir / "feature_columns.json").write_text(
        json.dumps(artifact.get("feature_columns", []), indent=2), encoding="utf-8"
    )
    tick("Saved metadata and feature schema")

    if artifact.get("preprocessor") is not None:
        joblib.dump(artifact["preprocessor"], bundle_dir / "preprocessor.pkl")
        try:
            num_pipe = artifact["preprocessor"].named_transformers_.get("num")
            if num_pipe is not None:
                scaler = num_pipe.named_steps.get("scaler")
                imputer = num_pipe.named_steps.get("imputer")
                if scaler is not None:
                    joblib.dump(scaler, bundle_dir / "scaler.pkl")
                if imputer is not None:
                    joblib.dump(imputer, bundle_dir / "imputer.pkl")
        except Exception:
            pass
    if artifact.get("label_encoder") is not None:
        joblib.dump(artifact["label_encoder"], bundle_dir / "label_encoder.pkl")
    if artifact.get("unknown_detector") is not None:
        joblib.dump(artifact["unknown_detector"], bundle_dir / "unknown_detector.pkl")
    tick("Saved preprocessing and auxiliary components")

    model_name = str(artifact.get("model_name", "model"))
    model_obj = artifact.get("model")

    if model_name.startswith("tensorflow_"):
        # TensorFlow exports: native keras + pipeline companions.
        keras_model = getattr(model_obj, "model_", None)
        if keras_model is not None and hasattr(keras_model, "save"):
            keras_model.save(bundle_dir / "model.keras")
            try:
                keras_model.save(bundle_dir / "model.h5")
            except Exception:
                pass
        else:
            joblib.dump(model_obj, bundle_dir / "model.pkl")
    else:
        # Tree/MLP/unsupervised default export.
        joblib.dump(model_obj, bundle_dir / "model.pkl")
    tick("Saved core model file")

    # Keep a complete package for guaranteed reloading in-app.
    joblib.dump(artifact, bundle_dir / "full_artifact.pkl")
    tick("Saved full artifact snapshot")

    zip_path = export_dir / f"{stem}_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in bundle_dir.rglob("*"):
            if file.is_file():
                zf.write(file, arcname=file.relative_to(bundle_dir))
    tick("Created bundle zip")

    return zip_path
