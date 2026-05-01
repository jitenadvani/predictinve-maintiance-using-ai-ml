from __future__ import annotations

import json
import io
import re
import zipfile
import itertools
import base64
from pathlib import Path
from collections.abc import Callable
from datetime import datetime
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pandas.io.formats.style import Styler
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.activity_logs import append_activity_log, detailed_log_view, load_activity_logs, short_log_view
from src.auth import authenticate_user, reset_password, signup_user, verify_user_password
from src.config import ensure_directories, ensure_user_directories, get_user_artifacts_dir, get_user_data_dir, get_user_registry_file
from src.data_validation import validate_inference_dataframe, validate_new_training_batch, validate_training_dataframe
from src.inference import run_inference
from src.model_registry import build_model_registry, export_model_bundle, log_inference_run
from src.models import build_model_groups, list_supported_unsupervised_models
from src.rnd_analysis import (
    baseline_label_separation,
    labelwise_feature_shift,
    label_distribution_comparison,
    label_consistency_check,
    mismatch_matrix,
    old_vs_new_drift,
    old_new_label_similarity,
    pca_projection,
    prepare_numeric_frame,
    same_label_continuity_table,
    top_separating_features,
)
from src.storage import (
    delete_dataset,
    list_datasets,
    load_dataset,
    register_dataset,
    rename_dataset,
    sync_artifact_dataset_label,
)
from src.super_training import (
    SUPER_LABEL_SEQUENCE as SUPER_LABEL_SEQUENCE_BACKEND,
    build_super_registry,
    dataset_label as super_dataset_label,
    delete_super_artifact,
    ensure_super_training_dirs,
    evaluate_super_models_on_input,
    list_super_datasets,
    load_super_artifact,
    load_super_dataset,
    parse_super_input,
    register_super_dataset,
    train_super_combo_models,
)
from src.txt_converter import filter_time_window, parse_vibration_text, reorder_columns_19, to_datetime_series
from src.training import (
    delete_artifact,
    list_artifacts,
    load_artifact,
    rename_artifact_display_name,
    train_supervised,
    train_unsupervised,
    TrainingConfig,
)

ensure_directories()

TARGET_COLUMN = "Label"
DEFAULT_LABEL_MAP = {
    "0": "Normal_Mode",
    "1": "Seal Failure",
    "2": "Bearing",
    "3": "Shaft Misalignment",
    "4": "Unbalance_impeller",
    "5": "Cavitation",
}
REVERSE_LABEL_MAP = {v: k for k, v in DEFAULT_LABEL_MAP.items()}
METRIC_COLUMNS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
DEFAULT_CV_FOLDS = 5
DEFAULT_TF_EPOCHS = 50
DEFAULT_TF_BATCH_SIZE = 64
MODEL_NAME_MAP = {
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "mlp_classifier": "MLP Neural Net",
    "tensorflow_dense": "TensorFlow Dense",
    "tensorflow_lstm": "TensorFlow LSTM",
    "isolation_forest": "Isolation Forest",
    "one_class_svm": "One-Class SVM",
    "kmeans": "K-Means",
}
SUPER_LABEL_SEQUENCE = list(SUPER_LABEL_SEQUENCE_BACKEND)
DISPLAY_DECIMALS = 2


def round_display_df(df: pd.DataFrame, decimals: int = DISPLAY_DECIMALS) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return df
    out = df.copy()
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        out[numeric_cols] = out[numeric_cols].round(decimals)
    return out


def round_display_styler(styler: Styler, decimals: int = DISPLAY_DECIMALS) -> Styler:
    try:
        base_df = styler.data
        if isinstance(base_df, pd.DataFrame):
            numeric_cols = base_df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols):
                fmt = {col: f"{{:.{decimals}f}}" for col in numeric_cols}
                return styler.format(fmt)
    except Exception:
        return styler
    return styler


_orig_st_dataframe = st.dataframe
_orig_st_table = st.table


def _st_dataframe_rounded(data, *args, **kwargs):
    if isinstance(data, pd.DataFrame):
        data = round_display_df(data)
    elif isinstance(data, Styler):
        data = round_display_styler(data)
    return _orig_st_dataframe(data, *args, **kwargs)


def _st_table_rounded(data, *args, **kwargs):
    if isinstance(data, pd.DataFrame):
        data = round_display_df(data)
    elif isinstance(data, Styler):
        data = round_display_styler(data)
    return _orig_st_table(data, *args, **kwargs)


st.dataframe = _st_dataframe_rounded
st.table = _st_table_rounded


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { font-family: "Segoe UI", Tahoma, sans-serif; }
        [data-baseweb="tab"] { font-weight: 600; }
        .stButton>button { border-radius: 8px; font-weight: 600; }
        .stApp [data-testid="block-container"] { max-width: 100%; }

        /* Medium laptop screens */
        @media (max-width: 1366px) {
            .stApp [data-testid="block-container"] {
                padding-left: 0.8rem;
                padding-right: 0.8rem;
                padding-top: 0.6rem;
            }
            .stApp [data-testid="stHorizontalBlock"] {
                gap: 0.4rem !important;
            }
            .stApp [data-testid="stMetric"] {
                padding: 0.35rem 0.45rem !important;
            }
            .stApp [data-testid="stDataFrame"] {
                font-size: 0.88rem;
            }
        }

        /* Small laptop / tablet width */
        @media (max-width: 1100px) {
            .stApp [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            .stApp [data-testid="column"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
                width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def normalize_label_key(value) -> str:
    try:
        return str(int(float(value)))
    except Exception:
        return str(value).strip()


def map_label_name(value) -> str:
    key = normalize_label_key(value)
    return DEFAULT_LABEL_MAP.get(key, str(value))


def map_label_code(value) -> str:
    normalized = normalize_label_key(value)
    if normalized in DEFAULT_LABEL_MAP:
        return normalized
    return REVERSE_LABEL_MAP.get(str(value), "unknown")


def pretty_model_name(model_key: str) -> str:
    return MODEL_NAME_MAP.get(model_key, model_key)


def display_model_name(model_key: str, custom_name: str | None = None) -> str:
    if custom_name is not None and str(custom_name).strip():
        return str(custom_name).strip()
    return pretty_model_name(model_key)


def current_session_id() -> str:
    return str(st.session_state.get("auth_session_id", "")).strip()


def resolve_active_user_id() -> str:
    auth_user = st.session_state.get("auth_user")
    if isinstance(auth_user, dict):
        login_id = str(auth_user.get("login_id", "")).strip()
        if login_id:
            return login_id
    if isinstance(auth_user, str) and auth_user.strip():
        return auth_user.strip()
    username = str(st.session_state.get("username", "")).strip()
    if username:
        return username
    return ""


def write_activity_log(
    user_id: str,
    category: str,
    action: str,
    summary: str,
    *,
    status: str = "success",
    target_type: str | None = None,
    target_name: str | None = None,
    details: dict | None = None,
) -> None:
    if not str(user_id).strip():
        return
    try:
        append_activity_log(
            user_id=user_id,
            category=category,
            action=action,
            summary=summary,
            status=status,
            session_id=current_session_id(),
            target_type=target_type,
            target_name=target_name,
            details=details,
        )
    except Exception:
        pass


def order_labels_for_display(labels: list[str]) -> list[str]:
    unique_labels = list(
        dict.fromkeys(
            [
                str(lbl).strip()
                for lbl in labels
                if str(lbl).strip() and str(lbl).strip().lower() not in {"nan", "none"}
            ]
        )
    )

    def sort_key(lbl: str) -> tuple[int, int | str]:
        code = map_label_code(lbl)
        if code != "unknown":
            return (0, int(code))
        try:
            return (0, int(float(lbl)))
        except Exception:
            return (1, lbl)

    return sorted(unique_labels, key=sort_key)


def sort_dataset_entries(entries: list[dict], sort_by: str, ascending: bool) -> list[dict]:
    data = list(entries)
    if sort_by == "registered_at":
        return sorted(data, key=lambda e: str(e.get("registered_at", "")), reverse=not ascending)
    if sort_by == "rows":
        return sorted(data, key=lambda e: int(e.get("rows", 0)), reverse=not ascending)
    if sort_by == "name":
        return sorted(data, key=lambda e: str(e.get("base_name", e.get("name", ""))).lower(), reverse=not ascending)
    if sort_by == "version":
        return sorted(data, key=lambda e: int(e.get("version", 0)), reverse=not ascending)
    return data


def default_model_hparam_overrides(tf_epochs: int, tf_batch_size: int) -> dict[str, dict]:
    return {
        "random_forest": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "class_weight": "balanced_subsample",
        },
        "decision_tree": {
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
        },
        "knn": {
            "n_neighbors": 11,
            "weights": "distance",
            "metric": "minkowski",
            "p": 2,
        },
        "xgboost": {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        },
        "catboost": {
            "iterations": 400,
            "depth": 6,
            "learning_rate": 0.05,
            "verbose": False,
        },
        "mlp_classifier": {
            "hidden_layer_sizes": [128, 64],
            "alpha": 0.0001,
            "max_iter": 300,
            "early_stopping": True,
        },
        "tensorflow_dense": {
            "epochs": tf_epochs,
            "batch_size": tf_batch_size,
            "verbose": 0,
        },
        "tensorflow_lstm": {
            "epochs": tf_epochs,
            "batch_size": tf_batch_size,
            "verbose": 0,
        },
    }


def default_unsupervised_hparam_overrides() -> dict[str, dict]:
    return {
        "isolation_forest": {
            "n_estimators": 300,
            "contamination": "auto",
        },
        "one_class_svm": {
            "kernel": "rbf",
            "nu": 0.03,
            "gamma": "scale",
        },
        "kmeans": {
            "n_clusters": 11,
            "distance_quantile": 0.98,
            "n_init": 10,
            "max_iter": 300,
        },
    }


def _safe_import_token(text: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text).strip())
    return token or "model"


def _load_uploaded_artifact_payload(
    uploaded_file,
    import_mode: str,
) -> tuple[object | None, list[str], str | None]:
    """
    Returns:
    - loaded payload object (artifact dict or raw model object),
    - bundle file list (zip mode; otherwise []),
    - error message if failed.
    """
    if import_mode == "Full artifact (.pkl/.joblib)":
        try:
            payload = joblib.load(io.BytesIO(uploaded_file.getvalue()))
            return payload, [], None
        except Exception as exc:
            return None, [], f"Failed to load artifact file: {exc}"

    # Zip bundle mode.
    try:
        with zipfile.ZipFile(io.BytesIO(uploaded_file.getvalue()), "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            full_candidates = [n for n in names if n.endswith("full_artifact.pkl")]
            if not full_candidates:
                return (
                    None,
                    names,
                    "Bundle does not include `full_artifact.pkl`. "
                    "Please export bundle from this software or upload a full artifact file.",
                )
            artifact_bytes = zf.read(full_candidates[0])
            payload = joblib.load(io.BytesIO(artifact_bytes))
            if not isinstance(payload, dict):
                return None, names, "`full_artifact.pkl` is not a valid artifact dictionary."
            return payload, names, None
    except Exception as exc:
        return None, [], f"Failed to read ZIP bundle: {exc}"


class IdentityPreprocessor:
    """Fallback preprocessor for externally imported raw models."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return frame.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()


def _build_numeric_preprocessor(feature_columns: list[str], fit_df: pd.DataFrame) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_pipeline, feature_columns)],
        remainder="drop",
    )
    X_fit = fit_df[feature_columns].copy().apply(pd.to_numeric, errors="coerce")
    preprocessor.fit(X_fit)
    return preprocessor


def _guess_model_name_from_object(model_obj: object) -> str:
    cls_name = model_obj.__class__.__name__.lower()
    if "xgb" in cls_name or "xgboost" in cls_name:
        return "xgboost"
    if "catboost" in cls_name:
        return "catboost"
    if "randomforest" in cls_name:
        return "random_forest"
    if "decisiontree" in cls_name:
        return "decision_tree"
    if "kneighbors" in cls_name or cls_name == "knn":
        return "knn"
    if "kmeans" in cls_name:
        return "kmeans"
    if "mlp" in cls_name:
        return "mlp_classifier"
    if "lstm" in cls_name:
        return "tensorflow_lstm"
    if "keras" in cls_name or "tensorflow" in cls_name:
        return "tensorflow_dense"
    if "isolationforest" in cls_name:
        return "isolation_forest"
    if "oneclasssvm" in cls_name:
        return "one_class_svm"
    return _safe_import_token(cls_name)


def _normalize_imported_artifact(
    artifact: dict,
    import_kind: str,
    dataset_name_override: str | None = None,
    imported_by: str | None = None,
    import_source_file: str | None = None,
) -> tuple[dict | None, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(artifact, dict):
        return None, ["Artifact content is not a dictionary."], warnings

    model_name = str(artifact.get("model_name", "")).strip()
    if not model_name:
        errors.append("Missing required field: `model_name`.")

    feature_columns = artifact.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        errors.append("Missing/invalid `feature_columns` list.")

    if artifact.get("preprocessor") is None:
        errors.append("Missing required field: `preprocessor`.")
    if artifact.get("model") is None:
        errors.append("Missing required field: `model`.")

    artifact_type = str(artifact.get("type", "")).strip().lower()
    if artifact_type not in {"supervised", "unsupervised"}:
        # Infer when older/external artifact does not carry type explicitly.
        if artifact.get("label_encoder") is not None:
            artifact_type = "supervised"
        elif artifact.get("normal_label") is not None:
            artifact_type = "unsupervised"
        else:
            artifact_type = "supervised"
        warnings.append(f"`type` not explicit. Inferred as `{artifact_type}`.")

    expected_type: str | None = None
    if import_kind == "Supervised":
        expected_type = "supervised"
    elif import_kind == "Neural Network":
        expected_type = "supervised"
    elif import_kind == "TensorFlow":
        expected_type = "supervised"
        if not model_name.startswith("tensorflow_"):
            warnings.append("Selected kind is TensorFlow but model_name does not start with `tensorflow_`.")
    elif import_kind == "Unsupervised":
        expected_type = "unsupervised"

    if expected_type is not None and artifact_type != expected_type:
        errors.append(f"Model kind/type mismatch: selected `{import_kind}`, artifact type `{artifact_type}`.")

    if artifact_type == "supervised" and artifact.get("label_encoder") is None:
        errors.append("Supervised artifact must include `label_encoder`.")

    if artifact_type == "unsupervised":
        if artifact.get("normal_label") in {None, ""}:
            warnings.append("`normal_label` missing for unsupervised model. Defaulting to `Normal_Mode`.")
            artifact["normal_label"] = "Normal_Mode"
        # Ensure inference branch gets anomaly-style behavior.
        artifact["type"] = "unsupervised"
    else:
        artifact["type"] = "supervised"

    if errors:
        return None, errors, warnings

    now_str = datetime.now().isoformat(timespec="seconds")
    if dataset_name_override and dataset_name_override.strip():
        artifact["dataset_name"] = dataset_name_override.strip()
    else:
        artifact["dataset_name"] = str(artifact.get("dataset_name", "imported_dataset")).strip() or "imported_dataset"

    artifact["scenario"] = (
        str(artifact.get("scenario", "")).strip()
        or ("imported_unsupervised" if artifact_type == "unsupervised" else "imported_supervised")
    )
    if "metrics" not in artifact or not isinstance(artifact.get("metrics"), dict):
        artifact["metrics"] = {
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
        }
    artifact["model_group"] = str(
        artifact.get(
            "model_group",
            "unsupervised"
            if artifact_type == "unsupervised"
            else ("neural_network" if model_name in {"mlp_classifier", "tensorflow_dense", "tensorflow_lstm"} else "supervised"),
        )
    )
    artifact["created_at"] = str(artifact.get("created_at", now_str))
    try:
        artifact["model_version"] = int(artifact.get("model_version", 1))
    except Exception:
        artifact["model_version"] = 1

    if not str(artifact.get("model_id", "")).strip():
        artifact["model_id"] = f"IMPORTED-{_safe_import_token(model_name).upper()}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    artifact["imported_model"] = True
    artifact["imported_at"] = now_str
    artifact["imported_by"] = str(imported_by or artifact.get("imported_by") or "").strip() or "unknown"
    artifact["import_source_file"] = (
        str(import_source_file or artifact.get("import_source_file") or "").strip() or "unknown"
    )
    artifact["dataset_id"] = artifact.get("dataset_id")
    artifact["target_column"] = str(artifact.get("target_column", TARGET_COLUMN))
    return artifact, errors, warnings


def _save_imported_artifact(user_id: str, artifact: dict) -> Path:
    ensure_user_directories(user_id)
    artifacts_dir = get_user_artifacts_dir(user_id)
    dataset_token = _safe_import_token(str(artifact.get("dataset_name", "imported_dataset")))
    scenario_token = _safe_import_token(str(artifact.get("scenario", "imported_model")))
    model_token = _safe_import_token(str(artifact.get("model_name", "model")))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"{dataset_token}__{scenario_token}__{model_token}__imported__{stamp}.pkl"
    out_path = artifacts_dir / out_name
    n = 1
    while out_path.exists():
        out_name = f"{dataset_token}__{scenario_token}__{model_token}__imported__{stamp}_{n}.pkl"
        out_path = artifacts_dir / out_name
        n += 1
    joblib.dump(artifact, out_path)
    return out_path


def dashboard_pref_file(user_id: str) -> Path:
    return get_user_data_dir(user_id) / "dashboard_prefs.json"


def load_dashboard_prefs(user_id: str) -> dict:
    file = dashboard_pref_file(user_id)
    if not file.exists():
        return {"pinned_artifacts": []}
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"pinned_artifacts": []}
        data.setdefault("pinned_artifacts", [])
        return data
    except Exception:
        return {"pinned_artifacts": []}


def save_dashboard_prefs(user_id: str, prefs: dict) -> None:
    file = dashboard_pref_file(user_id)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(prefs, indent=2), encoding="utf-8")


def parse_time_column_dashboard(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    out = df.copy()
    if "Time" not in out.columns:
        return out, False
    parsed = pd.to_datetime(out["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    if parsed.isna().all():
        parsed = pd.to_datetime(out["Time"], errors="coerce", dayfirst=True)
    if parsed.isna().all():
        return out, False
    out["Time"] = parsed
    return out, True


def dashboard_fault_name(value) -> str:
    raw = str(value)
    code = map_label_code(raw)
    if code in DEFAULT_LABEL_MAP:
        return DEFAULT_LABEL_MAP[code]
    return raw


def dashboard_health_index(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    normal_mask = df["Predicted_Fault_Name"].astype(str).isin({"Normal_Mode", "Normal Mode", "normal"})
    normal_pct = float(normal_mask.mean())
    if "confidence" in df.columns:
        conf = pd.to_numeric(df["confidence"], errors="coerce")
        avg_conf = float(conf.mean()) if conf.notna().any() else 0.5
    else:
        avg_conf = 0.5
    unknown_ratio = float(pd.to_numeric(df.get("is_unknown", False), errors="coerce").fillna(0).mean())
    score = (0.45 * normal_pct) + (0.35 * avg_conf) + (0.20 * (1.0 - unknown_ratio))
    return round(max(0.0, min(100.0, score * 100.0)), 2)


def dashboard_health_status(health_index: float) -> tuple[str, str]:
    if health_index >= 85:
        return "Excellent", "#10b981"
    if health_index >= 70:
        return "Good", "#3b82f6"
    if health_index >= 50:
        return "Fair", "#f59e0b"
    return "Critical", "#ef4444"


def dominant_feature_for_fault(
    df: pd.DataFrame,
    *,
    fault_column: str = "Predicted_Fault_Name",
    target_fault: str | None = None,
) -> dict[str, float | str]:
    if df.empty or fault_column not in df.columns:
        return {"fault": str(target_fault or "NA"), "feature": "NA", "score": np.nan}

    local = df.copy()
    local[fault_column] = local[fault_column].astype(str)
    if target_fault is None:
        counts = local[fault_column].value_counts()
        if counts.empty:
            return {"fault": "NA", "feature": "NA", "score": np.nan}
        target_fault = str(counts.index[0])

    fault_rows = local[local[fault_column].astype(str) == str(target_fault)].copy()
    if fault_rows.empty:
        return {"fault": str(target_fault), "feature": "NA", "score": np.nan}

    excluded = {
        "Label",
        "Time",
        "predicted_label",
        "Predicted_Fault_Name",
        "prediction_status",
        "is_unknown",
        "unknown_score",
        "confidence",
        "Predicted_Label",
        "Predicted_Fault",
        "Prediction_Status",
        "Anomaly_Score",
        "Is_Unknown",
    }
    numeric_cols = [
        c for c in local.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(local[c])
    ]
    if not numeric_cols:
        return {"fault": str(target_fault), "feature": "NA", "score": np.nan}

    best_feature = "NA"
    best_score = -np.inf
    for col in numeric_cols:
        all_v = pd.to_numeric(local[col], errors="coerce")
        fault_v = pd.to_numeric(fault_rows[col], errors="coerce")
        if fault_v.notna().sum() < 3:
            continue
        all_mean = float(all_v.mean()) if all_v.notna().any() else np.nan
        all_std = float(all_v.std(ddof=0)) if all_v.notna().any() else np.nan
        fault_mean = float(fault_v.mean()) if fault_v.notna().any() else np.nan
        if pd.isna(all_mean) or pd.isna(all_std) or pd.isna(fault_mean):
            continue
        score = abs(fault_mean - all_mean) / (all_std + 1e-9)
        if score > best_score:
            best_score = float(score)
            best_feature = str(col)

    if best_feature == "NA":
        return {"fault": str(target_fault), "feature": "NA", "score": np.nan}
    return {"fault": str(target_fault), "feature": best_feature, "score": float(best_score)}


def dashboard_time_series_plot(df: pd.DataFrame, features: list[str], title: str):
    fig = go.Figure()
    for feat in features:
        if feat in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["Time"],
                    y=df[feat],
                    mode="lines",
                    name=feat,
                    line=dict(width=2),
                )
            )
    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Value",
        height=420,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def parse_csv_or_txt_upload(uploaded, txt_label: str | None = None) -> tuple[pd.DataFrame, str]:
    ext = Path(str(uploaded.name)).suffix.lower()
    if ext == ".csv":
        return pd.read_csv(uploaded), str(uploaded.name)
    if ext == ".txt":
        txt_content = uploaded.getvalue().decode("utf-8", errors="ignore")
        parsed = parse_vibration_text(txt_content)
        if parsed.empty:
            raise ValueError("No valid rows parsed from TXT file.")
        out = reorder_columns_19(parsed)
        if txt_label is not None:
            out[TARGET_COLUMN] = map_label_code(txt_label)
        return out, str(uploaded.name)
    raise ValueError("Unsupported file. Use CSV or TXT.")


def apply_optional_time_window_selector(
    df: pd.DataFrame,
    *,
    key_prefix: str,
    label_text: str = "Select particular time window",
) -> tuple[pd.DataFrame, bool]:
    out = df.copy()
    if "Time" not in out.columns:
        return out, False

    use_time_window = st.checkbox(label_text, value=False, key=f"{key_prefix}_time_toggle")
    if not use_time_window:
        return out, False

    time_dt = to_datetime_series(out["Time"])
    valid_mask = time_dt.notna()
    if valid_mask.sum() < 2:
        st.warning("Time window selection skipped: valid Time values are not enough.")
        return out, False

    out_valid = out.loc[valid_mask].copy()
    out_valid["_time_dt"] = time_dt.loc[valid_mask]
    min_t = out_valid["_time_dt"].min().to_pydatetime()
    max_t = out_valid["_time_dt"].max().to_pydatetime()
    if min_t >= max_t:
        st.info("Time range has a single timestamp; full data is kept.")
        out_valid = out_valid.drop(columns=["_time_dt"])
        return out_valid, False

    manual_mode = st.checkbox("Use manual start/end time input", value=False, key=f"{key_prefix}_time_manual")
    if manual_mode:
        c1, c2 = st.columns(2)
        start_raw = c1.text_input(
            "Start time (DD/MM/YYYY HH:MM:SS)",
            value=min_t.strftime("%d/%m/%Y %H:%M:%S"),
            key=f"{key_prefix}_time_start_text",
        )
        end_raw = c2.text_input(
            "End time (DD/MM/YYYY HH:MM:SS)",
            value=max_t.strftime("%d/%m/%Y %H:%M:%S"),
            key=f"{key_prefix}_time_end_text",
        )
        try:
            start_dt = pd.to_datetime(start_raw, dayfirst=True).to_pydatetime()
            end_dt = pd.to_datetime(end_raw, dayfirst=True).to_pydatetime()
        except Exception:
            st.warning("Invalid manual time format. Using full range.")
            start_dt, end_dt = min_t, max_t
    else:
        start_dt, end_dt = st.slider(
            "Time range",
            min_value=min_t,
            max_value=max_t,
            value=(min_t, max_t),
            format="DD/MM/YYYY HH:mm:ss",
            key=f"{key_prefix}_time_slider",
        )

    if start_dt > end_dt:
        start_dt, end_dt = end_dt, start_dt

    filtered = out_valid[(out_valid["_time_dt"] >= start_dt) & (out_valid["_time_dt"] <= end_dt)].copy()
    filtered = filtered.drop(columns=["_time_dt"])
    st.caption(f"Time filtered rows: {len(filtered)} / {len(out)}")
    return filtered, True


def _is_super_combo_artifact(artifact: dict) -> bool:
    return bool(artifact.get("super_training", False)) or str(artifact.get("scenario", "")).strip() == "super_combo_training"


def _prediction_fault_name_for_artifact(artifact: dict, row: pd.Series | dict) -> str:
    raw_label = str(row.get("predicted_label", "unknown"))
    if _is_super_combo_artifact(artifact):
        combo_labels = [str(x) for x in artifact.get("combo_labels", [])]
        combo_text = " + ".join(combo_labels) if combo_labels else "combo"
        pos_label = str(artifact.get("positive_class_label", "in_combo"))
        return f"Combo Match ({combo_text})" if raw_label == pos_label else "Outside Combo"
    model_type = str(artifact.get("type", "")).strip().lower()
    if model_type == "unsupervised":
        is_unknown = bool(row.get("is_unknown", False))
        return "Unknown/Anomaly" if is_unknown else "Normal_Mode"
    return dashboard_fault_name(raw_label)


def model_fault_ratio(result_df: pd.DataFrame, artifact: dict) -> float:
    if result_df.empty:
        return 0.0
    if _is_super_combo_artifact(artifact):
        pos_label = str(artifact.get("positive_class_label", "in_combo"))
        pred = result_df.get("predicted_label", pd.Series(dtype=object)).astype(str)
        return float((pred == pos_label).mean()) if len(pred) else 0.0
    model_type = str(artifact.get("type", "")).strip().lower()
    if model_type == "unsupervised":
        return float(pd.to_numeric(result_df.get("is_unknown", False), errors="coerce").fillna(0).mean())
    pred_name = result_df.get("Predicted_Fault_Name", pd.Series(dtype=object)).astype(str)
    if pred_name.empty:
        return 0.0
    normal_aliases = {"Normal_Mode", "Normal Mode", "normal", "Normal"}
    return float((~pred_name.isin(normal_aliases)).mean())


def render_inline_alert_banner(
    *,
    title: str,
    message: str,
    event_key: str,
    duration_ms: int = 5000,
    source: str = "multi_model_compare",
    user_id: str | None = None,
    log_context: dict | None = None,
) -> None:
    if not bool(st.session_state.get("alert_mode_enabled", True)):
        return
    visual_enabled = bool(st.session_state.get("alert_visual_enabled", True))
    sound_enabled = bool(st.session_state.get("alert_sound_enabled", True))
    if not visual_enabled and not sound_enabled:
        return
    last_key = st.session_state.get("_inline_alert_last_key")
    if str(last_key) == str(event_key):
        return
    st.session_state["_inline_alert_last_key"] = str(event_key)
    active_user = str(user_id or resolve_active_user_id()).strip()
    if active_user:
        details = {"source": str(source), "duration_ms": int(duration_ms)}
        if isinstance(log_context, dict):
            details.update(log_context)
        write_activity_log(
            active_user,
            "alert",
            "critical_alert_triggered",
            f"{title}: {message}",
            status="warning",
            target_type="alert",
            target_name=str(event_key),
            details=details,
        )
    duration_ms = max(600, int(duration_ms))
    cycles = max(2, int(round(duration_ms / 450)))
    banner_id = f"inline-alert-banner-{abs(hash(event_key))}"

    audio_html = ""
    alert_file = Path("nl_alert.mp3")
    if sound_enabled and alert_file.exists():
        try:
            audio_b64 = base64.b64encode(alert_file.read_bytes()).decode("ascii")
            audio_id = f"inline-alert-audio-{abs(hash(event_key))}"
            audio_html = (
                f"<audio id='{audio_id}' autoplay preload='auto' style='display:none;'>"
                f"<source src='data:audio/mpeg;base64,{audio_b64}' type='audio/mpeg'>"
                f"</audio>"
                f"<script>"
                f"setTimeout(function(){{"
                f"var a=document.getElementById('{audio_id}');"
                f"if(a){{try{{a.pause();a.currentTime=0;}}catch(e){{}}}}"
                f"}}, {duration_ms});"
                f"</script>"
            )
        except Exception:
            audio_html = ""

    if not visual_enabled:
        if audio_html:
            st.markdown(audio_html, unsafe_allow_html=True)
        return

    st.markdown(
        f"""
        <style>
        @keyframes inlineAlertBlink {{
            0% {{ opacity: 0.08; }}
            50% {{ opacity: 0.95; }}
            100% {{ opacity: 0.08; }}
        }}
        .inline-alert-wrap {{
            border: 2px solid #7f1d1d;
            border-radius: 12px;
            margin-bottom: 10px;
            padding: 18px 14px;
            color: #ffffff;
            background:
                radial-gradient(circle at center, rgba(255,255,255,0.14) 0%, rgba(255,255,255,0.03) 35%, rgba(0,0,0,0.0) 65%),
                rgba(127, 29, 29, 0.94);
            animation: inlineAlertBlink 0.45s linear {cycles};
            box-shadow: 0 0 28px rgba(127, 29, 29, 0.55);
            min-height: 86px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        .inline-alert-title {{
            font-weight: 800;
            letter-spacing: 0.6px;
            margin-bottom: 4px;
        }}
        .inline-alert-msg {{
            font-size: 13px;
            line-height: 1.35;
        }}
        </style>
        <div id="{banner_id}" class="inline-alert-wrap">
            <div class="inline-alert-title">{title}</div>
            <div class="inline-alert-msg">{message}</div>
        </div>
        <script>
        setTimeout(function(){{
            var el = document.getElementById('{banner_id}');
            if (el) {{
                el.remove();
            }}
        }}, {duration_ms});
        </script>
        {audio_html}
        """,
        unsafe_allow_html=True,
    )


def render_prediction_diagnostics_panel(
    result_df: pd.DataFrame,
    has_time: bool,
    artifact: dict,
    key_prefix: str,
    *,
    title: str | None = None,
    include_download: bool = True,
) -> dict[str, float | str]:
    if title:
        st.markdown(f"#### {title}")
    rows = int(len(result_df))
    unknown_ratio = float(pd.to_numeric(result_df.get("is_unknown", False), errors="coerce").fillna(0).mean()) if rows else 0.0
    conf_series = pd.to_numeric(result_df.get("confidence", np.nan), errors="coerce")
    avg_conf = float(conf_series.mean()) if conf_series.notna().any() else np.nan
    health_idx = dashboard_health_index(result_df)
    health_label, health_color = dashboard_health_status(health_idx)
    fault_ratio = model_fault_ratio(result_df, artifact)

    if "Predicted_Fault_Name" in result_df.columns and not result_df.empty:
        dominant_fault = str(result_df["Predicted_Fault_Name"].astype(str).value_counts().idxmax())
    else:
        dominant_fault = "NA"
    dominant_feature_info = dominant_feature_for_fault(
        result_df,
        fault_column="Predicted_Fault_Name" if "Predicted_Fault_Name" in result_df.columns else "Predicted_Fault_Name",
        target_fault=dominant_fault,
    )
    dominant_feature = str(dominant_feature_info.get("feature", "NA"))
    dominant_feature_score = float(pd.to_numeric(dominant_feature_info.get("score", np.nan), errors="coerce"))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", f"{rows:,}")
    m2.metric("Health Index", f"{health_idx:.2f}%")
    m3.metric("Fault ratio", f"{fault_ratio:.2%}")
    m4.metric("Unknown ratio", f"{unknown_ratio:.2%}")
    m5.metric("Avg confidence", "-" if pd.isna(avg_conf) else f"{avg_conf:.2f}")

    if health_idx <= 50.0:
        model_name_for_alert = display_model_name(
            str(artifact.get("model_name", "model")),
            custom_name=artifact.get("display_name"),
        )
        render_inline_alert_banner(
            title="Critical Alert",
            message=f"{model_name_for_alert}: Health Index {health_idx:.2f}% (<= 50).",
            event_key=f"{key_prefix}:{model_name_for_alert}:{rows}:{health_idx:.2f}",
            log_context={"model_name": model_name_for_alert, "health_index": round(float(health_idx), 2)},
            user_id=resolve_active_user_id(),
        )
    st.caption(f"Status: {health_label} | Dominant state: {dominant_fault}")
    if dominant_feature != "NA" and pd.notna(dominant_feature_score):
        st.caption(
            f"Dominant feature for `{dominant_fault}`: `{dominant_feature}` (shift score {dominant_feature_score:.2f} sigma)"
        )
    st.markdown(
        f"<div style='height:6px;border-radius:8px;background:{health_color};opacity:0.85;margin-bottom:8px;'></div>",
        unsafe_allow_html=True,
    )

    if "Predicted_Fault_Name" in result_df.columns and not result_df.empty:
        fault_counts = (
            result_df["Predicted_Fault_Name"]
            .astype(str)
            .value_counts()
            .rename_axis("fault")
            .reset_index(name="rows")
        )
        dist = px.bar(fault_counts, x="fault", y="rows", color="fault", title="Predicted Distribution")
        dist.update_layout(height=300, showlegend=False, margin=dict(l=20, r=20, t=50, b=30))
        st.plotly_chart(dist, use_container_width=True, key=f"{key_prefix}_dist")

    if has_time and "Time" in result_df.columns:
        exclude_cols = {
            "predicted_label",
            "Predicted_Fault_Name",
            "prediction_status",
            "is_unknown",
            "unknown_score",
            "confidence",
        }
        numeric_cols = [
            c
            for c in result_df.columns
            if c not in exclude_cols and c != "Time" and pd.api.types.is_numeric_dtype(result_df[c])
        ]
        default_feats = [c for c in ["Parameter-1", "Parameter-2", "Parameter-3"] if c in numeric_cols]
        if not default_feats:
            default_feats = numeric_cols[:3]
        selected_features = st.multiselect(
            "Trend features",
            options=numeric_cols,
            default=default_feats,
            key=f"{key_prefix}_trend_feats",
        )
        if selected_features:
            trend = dashboard_time_series_plot(result_df, selected_features, "Feature Trends")
            st.plotly_chart(trend, use_container_width=True, key=f"{key_prefix}_trend")

    show_cols = [
        c
        for c in ["Time", "predicted_label", "Predicted_Fault_Name", "prediction_status", "confidence", "unknown_score", "is_unknown"]
        if c in result_df.columns
    ]
    st.dataframe(result_df[show_cols].head(1200) if show_cols else result_df.head(1200), use_container_width=True, hide_index=True)

    if include_download:
        st.download_button(
            "Download predictions (CSV)",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key=f"{key_prefix}_dl_csv",
        )
    return {
        "rows": rows,
        "health_index": health_idx,
        "unknown_ratio": unknown_ratio,
        "avg_confidence": float(avg_conf) if pd.notna(avg_conf) else np.nan,
        "fault_ratio": fault_ratio,
        "dominant_fault": dominant_fault,
        "dominant_feature": dominant_feature,
        "dominant_feature_score": dominant_feature_score,
    }


def run_dashboard_inference(
    artifact: dict,
    df_raw: pd.DataFrame,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, bool]:
    df_time, has_time = parse_time_column_dashboard(df_raw)
    result_df = run_inference(artifact, df_time, progress_callback=progress_callback, chunk_size=1024)
    out = pd.concat([df_time.reset_index(drop=True), result_df.reset_index(drop=True)], axis=1)
    out["Predicted_Fault_Name"] = out.apply(lambda r: _prediction_fault_name_for_artifact(artifact, r), axis=1)
    return out, has_time


def figure_to_png_bytes(fig) -> bytes | None:
    try:
        return fig.to_image(format="png", scale=2)
    except Exception:
        return None


def dashboard_model_option_label(row: pd.Series) -> str:
    model_display = str(row.get("model_display", row.get("model_name", "model")))
    model_id = str(row.get("model_id", "NA"))
    dataset_name = str(row.get("dataset_name", "unknown"))
    model_source = str(row.get("model_source", "trained"))
    created_at = str(row.get("created_at", ""))[:19]
    f1 = float(row.get("f1_macro", 0.0))
    return f"{model_id} | {model_display} | ds={dataset_name} | src={model_source} | F1={f1:.2f} | {created_at}"


def show_operations_dashboard_native(user_id: str) -> None:
    st.subheader("Operations Dashboard")
    st.caption("Integrated real-time dashboard using models from your registry (no separate login).")

    artifacts = list_artifacts(user_id)
    dataset_entries = list_datasets(user_id)
    registry_df = build_model_registry(artifacts, dataset_entries, user_id)
    if registry_df.empty:
        st.warning("No models found. Train or import models first.")
        return

    view_df = registry_df.copy()
    view_df["model_display"] = view_df.apply(
        lambda r: display_model_name(str(r["model_name"]), r.get("custom_name")),
        axis=1,
    )
    view_df = view_df.sort_values(by="created_at_dt", ascending=False, na_position="last").reset_index(drop=True)

    prefs = load_dashboard_prefs(user_id)
    pinned_raw = prefs.get("pinned_artifacts", [])
    valid_paths = set(view_df["artifact_path"].astype(str).tolist())
    pinned_paths: list[str] = []
    seen_pins: set[str] = set()
    for p in pinned_raw:
        p_str = str(p)
        if p_str in valid_paths and p_str not in seen_pins:
            seen_pins.add(p_str)
            pinned_paths.append(p_str)
    if pinned_paths != list(pinned_raw):
        prefs["pinned_artifacts"] = pinned_paths
        save_dashboard_prefs(user_id, prefs)

    st.markdown("### Model Control Panel")
    fc1, fc2, fc3, fc4, fc5 = st.columns([1.1, 1.2, 1.0, 1.1, 0.9])
    family_filter = fc1.selectbox(
        "Category",
        ["all", "supervised", "neural_network", "tensorflow", "unsupervised"],
        index=0,
        key="ops_family_filter",
    )
    dataset_filter_options = ["all"] + sorted(view_df["dataset_name"].dropna().astype(str).unique().tolist())
    dataset_filter = fc2.selectbox("Dataset", dataset_filter_options, index=0, key="ops_dataset_filter")
    source_filter = fc3.selectbox(
        "Source",
        ["all", "trained", "imported"],
        index=0,
        key="ops_source_filter",
    )
    sort_choice = fc4.selectbox(
        "Sort models by",
        ["latest", "best_f1", "best_accuracy", "largest_dataset", "source"],
        index=0,
        key="ops_sort_choice",
    )
    only_pinned = fc5.checkbox("Only pinned", value=False, key="ops_only_pinned")

    filtered = view_df.copy()
    if family_filter != "all":
        filtered = filtered[filtered["model_family"] == family_filter]
    if dataset_filter != "all":
        filtered = filtered[filtered["dataset_name"] == dataset_filter]
    if source_filter != "all":
        filtered = filtered[filtered["model_source"] == source_filter]

    sort_col = {
        "latest": "created_at_dt",
        "best_f1": "f1_macro",
        "best_accuracy": "accuracy",
        "largest_dataset": "dataset_rows",
        "source": "model_source",
    }[sort_choice]
    filtered = filtered.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)
    if only_pinned:
        filtered = filtered[filtered["artifact_path"].isin(pinned_paths)].reset_index(drop=True)

    if filtered.empty:
        st.warning("No models match this filter.")
        return

    top_latest = filtered.sort_values(by="created_at_dt", ascending=False, na_position="last").iloc[0]
    top_f1 = filtered.sort_values(by="f1_macro", ascending=False, na_position="last").iloc[0]
    top_acc = filtered.sort_values(by="accuracy", ascending=False, na_position="last").iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest", str(top_latest["model_display"]))
    c2.metric("Best F1", str(top_f1["model_display"]), f"{float(top_f1['f1_macro']):.2f}")
    c3.metric("Best Accuracy", str(top_acc["model_display"]), f"{float(top_acc['accuracy']):.2f}")

    st.dataframe(
        filtered[
            [
                "model_id",
                "model_display",
                "model_family",
                "model_source",
                "dataset_name",
                "f1_macro",
                "accuracy",
                "fit_health",
                "total_seconds",
                "created_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Pinned Models")
    options_map = {dashboard_model_option_label(r): r["artifact_path"] for _, r in filtered.iterrows()}
    pin_choice = st.selectbox("Select model", list(options_map.keys()), key="ops_pin_choice")
    pin_path = options_map[pin_choice]
    pc1, pc2, pc3 = st.columns(3)
    if pc1.button("Pin Selected", key="ops_pin_btn"):
        if pin_path not in pinned_paths:
            pinned_paths.append(pin_path)
            prefs["pinned_artifacts"] = pinned_paths
            save_dashboard_prefs(user_id, prefs)
            st.success("Model pinned.")
            st.rerun()
    if pc2.button("Unpin Selected", key="ops_unpin_btn"):
        if pin_path in pinned_paths:
            pinned_paths = [p for p in pinned_paths if p != pin_path]
            prefs["pinned_artifacts"] = pinned_paths
            save_dashboard_prefs(user_id, prefs)
            st.success("Model unpinned.")
            st.rerun()
    if pc3.button("Clear Pinned", key="ops_clear_pin_btn", disabled=not pinned_paths):
        prefs["pinned_artifacts"] = []
        save_dashboard_prefs(user_id, prefs)
        st.success("Pinned list cleared.")
        st.rerun()

    pinned_df = view_df[view_df["artifact_path"].isin(pinned_paths)].copy()
    if not pinned_df.empty:
        pinned_df = pinned_df.sort_values(by="created_at_dt", ascending=False, na_position="last")
        st.dataframe(
            pinned_df[
                [
                    "model_id",
                    "model_display",
                    "model_family",
                    "model_source",
                    "dataset_name",
                    "f1_macro",
                    "accuracy",
                    "created_at",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No pinned models yet.")

    source_choice = st.radio(
        "Active model source",
        ["Pinned models", "Filtered models"],
        horizontal=True,
        key="ops_source_choice",
    )
    source_df = pinned_df if source_choice == "Pinned models" else filtered
    if source_df.empty and source_choice == "Pinned models":
        st.warning("Pinned list is empty. Switch to Filtered models or pin at least one model.")
        return
    if source_df.empty:
        st.warning("No models available for current source.")
        return

    source_df = source_df.sort_values(by="created_at_dt", ascending=False, na_position="last").reset_index(drop=True)
    active_options = {dashboard_model_option_label(r): r["artifact_path"] for _, r in source_df.iterrows()}
    active_label = st.selectbox("Active model for dashboard", list(active_options.keys()), key="ops_active_model")
    active_path = active_options[active_label]
    try:
        artifact = load_artifact(active_path)
    except Exception as exc:
        st.error(f"Failed to load selected model: {exc}")
        return

    with st.expander("Active model details", expanded=False):
        st.json(
            {
                "model_id": artifact.get("model_id"),
                "dataset_name": artifact.get("dataset_name"),
                "scenario": artifact.get("scenario"),
                "model_name": display_model_name(artifact.get("model_name", "unknown"), artifact.get("custom_name")),
                "model_group": artifact.get("model_group", artifact.get("type", "unknown")),
                "metrics": artifact.get("metrics", {}),
                "created_at": artifact.get("created_at"),
                "feature_count": len(artifact.get("feature_columns", [])),
            }
        )

    def render_prediction_panels(result_df: pd.DataFrame, has_time: bool, key_prefix: str) -> None:
        rows = len(result_df)
        unknown_ratio = (
            float(pd.to_numeric(result_df.get("is_unknown", False), errors="coerce").fillna(0).mean())
            if rows > 0
            else 0.0
        )
        conf_series = pd.to_numeric(result_df.get("confidence", np.nan), errors="coerce")
        avg_conf = float(conf_series.mean()) if conf_series.notna().any() else np.nan

        known_mask = ~pd.to_numeric(result_df.get("is_unknown", False), errors="coerce").fillna(0).astype(bool)
        if "Predicted_Fault_Name" in result_df.columns:
            known_faults = result_df.loc[known_mask, "Predicted_Fault_Name"].astype(str)
            if known_faults.empty:
                dominant_fault = "Unknown/Anomaly"
            else:
                dominant_fault = str(known_faults.value_counts().idxmax())
        else:
            dominant_fault = "NA"

        health_idx = dashboard_health_index(result_df)
        health_label, health_color = dashboard_health_status(health_idx)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rows", f"{rows:,}")
        m2.metric("Unknown ratio", f"{unknown_ratio:.2%}")
        m3.metric("Avg confidence", "-" if pd.isna(avg_conf) else f"{avg_conf:.2f}")
        m4.metric("Dominant fault", dominant_fault)
        m5.markdown(
            f"<div style='padding-top:8px'><b>Health Index:</b> "
            f"<span style='color:{health_color}; font-weight:700'>{health_idx:.2f} ({health_label})</span></div>",
            unsafe_allow_html=True,
        )

        if "Predicted_Fault_Name" in result_df.columns and not result_df.empty:
            fault_counts = (
                result_df["Predicted_Fault_Name"]
                .astype(str)
                .value_counts()
                .rename_axis("fault")
                .reset_index(name="rows")
            )
            bar = px.bar(
                fault_counts,
                x="fault",
                y="rows",
                color="fault",
                title="Predicted Fault Distribution",
            )
            bar.update_layout(height=320, xaxis_title="Fault", yaxis_title="Rows", showlegend=False)
            st.plotly_chart(bar, use_container_width=True)

        if has_time and "Time" in result_df.columns:
            exclude_cols = {
                "predicted_label",
                "Predicted_Fault_Name",
                "prediction_status",
                "is_unknown",
                "unknown_score",
            }
            numeric_cols = [
                c
                for c in result_df.columns
                if c not in exclude_cols and c != "Time" and pd.api.types.is_numeric_dtype(result_df[c])
            ]
            preferred = [c for c in [f"Parameter-{i}" for i in range(1, 20)] if c in numeric_cols]
            default_features = preferred[:3] if preferred else numeric_cols[:3]
            selected_features = st.multiselect(
                "Features to plot over time",
                options=numeric_cols,
                default=default_features,
                key=f"{key_prefix}_time_features",
            )
            if selected_features:
                time_fig = dashboard_time_series_plot(result_df, selected_features, "Feature Trends")
                unknown_rows = result_df[
                    pd.to_numeric(result_df.get("is_unknown", False), errors="coerce").fillna(0).astype(bool)
                ]
                marker_col = selected_features[0]
                if not unknown_rows.empty and marker_col in unknown_rows.columns:
                    time_fig.add_trace(
                        go.Scatter(
                            x=unknown_rows["Time"],
                            y=unknown_rows[marker_col],
                            mode="markers",
                            marker=dict(color="#ef4444", size=7),
                            name="Unknown/Anomaly markers",
                        )
                    )
                st.plotly_chart(time_fig, use_container_width=True)
            else:
                st.info("Select at least one numeric feature to plot.")
        else:
            st.info("No valid `Time` column found, so time-trend charts are skipped.")

        display_cols = [
            c
            for c in [
                "Time",
                "predicted_label",
                "Predicted_Fault_Name",
                "prediction_status",
                "confidence",
                "unknown_score",
                "is_unknown",
            ]
            if c in result_df.columns
        ]
        st.markdown("#### Prediction Output (sample)")
        st.dataframe(result_df[display_cols].head(1500) if display_cols else result_df.head(1500), use_container_width=True)

        st.download_button(
            "Download prediction output (CSV)",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name=f"dashboard_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key=f"{key_prefix}_download",
        )

    st.markdown("### Data Input")
    mode = st.radio(
        "Analysis mode",
        ["Single Pump File", "Fleet (Multiple Files)"],
        horizontal=True,
        key="ops_mode",
    )

    if mode == "Single Pump File":
        single_upload = st.file_uploader("Upload one pump CSV/TXT", type=["csv", "txt"], key="ops_single_upload")
        if single_upload is None:
            st.info("Upload a file to run dashboard analysis.")
            return

        pump_name = st.text_input("Pump name", value=Path(single_upload.name).stem, key="ops_single_pump_name")
        try:
            txt_label_choice = None
            if Path(str(single_upload.name)).suffix.lower() == ".txt":
                txt_label_choice = st.selectbox(
                    "TXT label (optional)",
                    ["none"] + SUPER_LABEL_SEQUENCE,
                    index=0,
                    key="ops_single_txt_label",
                )
            df_raw, _ = parse_csv_or_txt_upload(
                single_upload,
                txt_label=None if txt_label_choice in {None, "none"} else txt_label_choice,
            )
            df_raw, _ = apply_optional_time_window_selector(
                df_raw,
                key_prefix="ops_native_single_input",
                label_text="Select particular time window for this input",
            )
        except Exception as exc:
            st.error(f"Failed to read input file: {exc}")
            return

        st.caption(f"Loaded `{single_upload.name}` | shape: {df_raw.shape[0]} x {df_raw.shape[1]}")
        single_validation = validate_inference_dataframe(df_raw, artifact.get("feature_columns", []))
        for err in single_validation.errors:
            st.error(err)
        for warn in single_validation.warnings:
            st.warning(warn)
        if not single_validation.is_valid:
            return

        if st.button("Run Dashboard Inference", type="primary", key="ops_single_run"):
            progress = st.progress(0)
            status = st.empty()
            start = datetime.now()

            def on_single_progress(current: int, total: int, message: str) -> None:
                total = max(total, 1)
                progress.progress(min(current / total, 1.0))
                elapsed = (datetime.now() - start).total_seconds()
                eta = (elapsed / current) * (total - current) if current > 0 else 0.0
                status.info(f"{message} | {current}/{total} | Elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

            try:
                out_df, has_time = run_dashboard_inference(artifact, df_raw, progress_callback=on_single_progress)
                out_df["Pump_Name"] = pump_name
                progress.progress(1.0)
                elapsed = (datetime.now() - start).total_seconds()
                status.success(f"Analysis complete in {elapsed:.0f}s")
                st.session_state["ops_single_result"] = {"df": out_df, "has_time": has_time}
            except Exception as exc:
                st.error(f"Inference failed: {exc}")

        single_result = st.session_state.get("ops_single_result")
        if single_result:
            render_prediction_panels(single_result["df"], bool(single_result["has_time"]), "ops_single")

    else:
        fleet_uploads = st.file_uploader(
            "Upload multiple pump CSV/TXT files",
            type=["csv", "txt"],
            accept_multiple_files=True,
            key="ops_fleet_upload",
        )
        if not fleet_uploads:
            st.info("Upload multiple CSV/TXT files to run fleet analysis.")
            return

        if st.button("Run Fleet Analysis", type="primary", key="ops_fleet_run"):
            total_files = len(fleet_uploads)
            fleet_progress = st.progress(0)
            fleet_status = st.empty()
            fleet_start = datetime.now()
            fleet_results: dict[str, dict] = {}
            summary_rows: list[dict[str, str | float | int]] = []

            for idx, up in enumerate(fleet_uploads):
                pump_name = Path(up.name).stem
                try:
                    txt_label_choice = None
                    if Path(str(up.name)).suffix.lower() == ".txt":
                        txt_label_choice = st.selectbox(
                            f"TXT label for {up.name} (optional)",
                            ["none"] + SUPER_LABEL_SEQUENCE,
                            index=0,
                            key=f"ops_fleet_txt_label_{idx}",
                        )
                    df_raw, _ = parse_csv_or_txt_upload(
                        up,
                        txt_label=None if txt_label_choice in {None, "none"} else txt_label_choice,
                    )
                    df_raw, _ = apply_optional_time_window_selector(
                        df_raw,
                        key_prefix=f"ops_native_fleet_input_{idx}",
                        label_text=f"Select particular time window for {up.name}",
                    )
                except Exception as exc:
                    summary_rows.append(
                        {
                            "pump_name": pump_name,
                            "rows": 0,
                            "unknown_ratio": np.nan,
                            "health_index": np.nan,
                            "status": f"read_error: {exc}",
                        }
                    )
                    continue

                validation = validate_inference_dataframe(df_raw, artifact.get("feature_columns", []))
                if not validation.is_valid:
                    summary_rows.append(
                        {
                            "pump_name": pump_name,
                            "rows": int(len(df_raw)),
                            "unknown_ratio": np.nan,
                            "health_index": np.nan,
                            "status": "; ".join(validation.errors),
                        }
                    )
                    continue

                def on_fleet_progress(current: int, total: int, message: str) -> None:
                    total = max(total, 1)
                    file_fraction = min(current / total, 1.0)
                    global_fraction = min((idx + file_fraction) / max(total_files, 1), 1.0)
                    fleet_progress.progress(global_fraction)
                    elapsed = (datetime.now() - fleet_start).total_seconds()
                    eta = (elapsed / max(global_fraction, 0.01)) * (1.0 - global_fraction)
                    fleet_status.info(
                        f"{pump_name}: {message} | File {idx + 1}/{total_files} | Elapsed {elapsed:.0f}s | ETA {eta:.0f}s"
                    )

                try:
                    out_df, has_time = run_dashboard_inference(artifact, df_raw, progress_callback=on_fleet_progress)
                    out_df["Pump_Name"] = pump_name
                    unknown_ratio = float(
                        pd.to_numeric(out_df.get("is_unknown", False), errors="coerce").fillna(0).mean()
                    )
                    health_idx = dashboard_health_index(out_df)
                    known_faults = out_df.loc[
                        ~pd.to_numeric(out_df.get("is_unknown", False), errors="coerce").fillna(0).astype(bool),
                        "Predicted_Fault_Name",
                    ].astype(str)
                    dominant_fault = str(known_faults.value_counts().idxmax()) if not known_faults.empty else "Unknown/Anomaly"

                    fleet_results[pump_name] = {"df": out_df, "has_time": has_time}
                    summary_rows.append(
                        {
                            "pump_name": pump_name,
                            "rows": int(len(out_df)),
                            "dominant_fault": dominant_fault,
                            "unknown_ratio": unknown_ratio,
                            "health_index": health_idx,
                            "status": "ok",
                        }
                    )
                except Exception as exc:
                    summary_rows.append(
                        {
                            "pump_name": pump_name,
                            "rows": int(len(df_raw)),
                            "unknown_ratio": np.nan,
                            "health_index": np.nan,
                            "status": f"inference_error: {exc}",
                        }
                    )

            fleet_progress.progress(1.0)
            fleet_elapsed = (datetime.now() - fleet_start).total_seconds()
            fleet_status.success(f"Fleet analysis completed in {fleet_elapsed:.0f}s")
            st.session_state["ops_fleet_results"] = fleet_results
            st.session_state["ops_fleet_summary"] = pd.DataFrame(summary_rows)

        fleet_summary_df = st.session_state.get("ops_fleet_summary")
        fleet_results = st.session_state.get("ops_fleet_results", {})
        if isinstance(fleet_summary_df, pd.DataFrame) and not fleet_summary_df.empty:
            st.markdown("#### Fleet Summary")
            st.dataframe(fleet_summary_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Fleet Summary CSV",
                data=fleet_summary_df.to_csv(index=False).encode("utf-8"),
                file_name=f"fleet_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="ops_fleet_summary_dl",
            )

        if isinstance(fleet_results, dict) and fleet_results:
            pump_options = sorted(fleet_results.keys())
            selected_pump = st.selectbox("Inspect one pump result", pump_options, key="ops_fleet_inspect")
            selected_payload = fleet_results[selected_pump]
            render_prediction_panels(selected_payload["df"], bool(selected_payload["has_time"]), "ops_fleet_single")

            if len(pump_options) >= 2:
                st.markdown("#### Multi-Pump Feature Comparison")
                common_features: set[str] | None = None
                for payload in fleet_results.values():
                    df_v = payload["df"]
                    local_numeric = {
                        c
                        for c in df_v.columns
                        if c != "Time" and pd.api.types.is_numeric_dtype(df_v[c])
                    }
                    common_features = local_numeric if common_features is None else common_features.intersection(local_numeric)

                if common_features:
                    excluded = {"is_unknown", "confidence", "unknown_score"}
                    feature_choices = sorted([c for c in common_features if c not in excluded])
                else:
                    feature_choices = []

                if feature_choices:
                    selected_feature = st.selectbox(
                        "Select feature to compare across pumps",
                        feature_choices,
                        key="ops_fleet_compare_feature",
                    )
                    fig = go.Figure()
                    for pump_name in pump_options:
                        data_obj = fleet_results[pump_name]
                        df_p = data_obj["df"]
                        if selected_feature not in df_p.columns:
                            continue
                        x_axis = df_p["Time"] if bool(data_obj.get("has_time")) and "Time" in df_p.columns else np.arange(len(df_p))
                        y_axis = pd.to_numeric(df_p[selected_feature], errors="coerce")
                        fig.add_trace(
                            go.Scatter(
                                x=x_axis,
                                y=y_axis,
                                mode="lines",
                                name=pump_name,
                            )
                        )
                    fig.update_layout(
                        title=f"{selected_feature} comparison across pumps",
                        height=420,
                        xaxis_title="Time / Index",
                        yaxis_title=selected_feature,
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No common numeric feature found across valid fleet files.")

            combined_rows: list[pd.DataFrame] = []
            for pump_name, payload in fleet_results.items():
                df_c = payload["df"].copy()
                if "Pump_Name" not in df_c.columns:
                    df_c["Pump_Name"] = pump_name
                combined_rows.append(df_c)
            if combined_rows:
                combined_df = pd.concat(combined_rows, ignore_index=True)
                st.download_button(
                    "Download Combined Fleet Predictions",
                    data=combined_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"fleet_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    key="ops_fleet_all_dl",
                )


def show_operations_dashboard(user_id: str) -> None:
    dashboard_file = Path("dashboard.py")
    if not dashboard_file.exists():
        st.warning("`dashboard.py` not found. Showing built-in Operations Dashboard.")
        show_operations_dashboard_native(user_id)
        return

    try:
        dashboard_code = dashboard_file.read_text(encoding="utf-8", errors="ignore")
        dashboard_code = dashboard_code.lstrip("\ufeff")
    except Exception as exc:
        st.error(f"Unable to read `dashboard.py`: {exc}")
        show_operations_dashboard_native(user_id)
        return

    placeholder_marker = "This standalone file is now merged into the main application."
    if placeholder_marker in dashboard_code:
        st.warning(
            "`dashboard.py` currently contains the lightweight placeholder, not the full dashboard logic."
        )
        st.caption(
            "Replace `dashboard.py` with your original full dashboard file. "
            "This tab executes that file directly so UI/logic remains exactly the same."
        )
        show_operations_dashboard_native(user_id)
        return

    st.session_state.username = user_id
    st.session_state["_dashboard_embedded_mode"] = True

    try:
        exec_globals = {
            "__name__": "dashboard_embed",
            "__file__": str(dashboard_file.resolve()),
        }
        exec(compile(dashboard_code, str(dashboard_file.resolve()), "exec"), exec_globals, exec_globals)
    except Exception as exc:
        st.error(f"`dashboard.py` execution failed: {exc}")
        show_operations_dashboard_native(user_id)
    finally:
        st.session_state.pop("_dashboard_embedded_mode", None)


def dataset_label(entry: dict) -> str:
    ds_id = entry.get("dataset_id", "DS-NA")
    base = entry.get("base_name", entry.get("name", "dataset"))
    version = int(entry.get("version", 1))
    rows = int(entry.get("rows", 0))
    reg = str(entry.get("registered_at", ""))[:19]
    return f"{ds_id} | {base} v{version:03d} | rows={rows} | {reg}"


def ensure_default_baseline_dataset(user_id: str) -> dict | None:
    datasets = list_datasets(user_id)
    for d in datasets:
        src = str(d.get("source_filename", "")).lower()
        base = str(d.get("base_name", d.get("name", ""))).lower()
        if src == "vibration_19param_default.csv" or base == "vibration_19param_default_baseline":
            return d

    baseline_path = Path("Vibration_19param_Default.csv")
    if not baseline_path.exists():
        return None

    try:
        baseline_df = pd.read_csv(baseline_path)
    except Exception:
        return None

    return register_dataset(
        name="Vibration_19param_Default_baseline",
        source_filename=baseline_path.name,
        dataframe=baseline_df,
        user_id=user_id,
    )


def rnd_risk_level(
    continuity_rate: float | None,
    mismatch_rate: float | None,
    avg_shift: float | None,
    high_drift_ratio: float | None,
) -> str:
    score = 0
    if continuity_rate is not None and pd.notna(continuity_rate):
        if continuity_rate < 0.7:
            score += 2
        elif continuity_rate < 0.85:
            score += 1
    if mismatch_rate is not None and pd.notna(mismatch_rate):
        if mismatch_rate > 0.2:
            score += 2
        elif mismatch_rate > 0.1:
            score += 1
    if avg_shift is not None and pd.notna(avg_shift):
        if avg_shift > 1.5:
            score += 2
        elif avg_shift > 0.8:
            score += 1
    if high_drift_ratio is not None and pd.notna(high_drift_ratio):
        if high_drift_ratio > 0.2:
            score += 1

    if score >= 4:
        return "high_risk"
    if score >= 2:
        return "medium_risk"
    return "low_risk"


def build_label_alignment_summary(consistency_df: pd.DataFrame, expected_labels: list[str]) -> pd.DataFrame:
    cols = [
        "uploaded_label",
        "rows_with_label",
        "top_old_pattern",
        "top_pattern_match_pct",
        "declared_label_match_pct",
        "quality_status",
        "status_label",
        "interpretation",
    ]
    if consistency_df.empty or "given_label" not in consistency_df.columns:
        return pd.DataFrame(columns=cols)

    ctab_counts = pd.crosstab(consistency_df["given_label"], consistency_df["matched_pattern_label"])
    ctab_counts = ctab_counts.reindex(index=expected_labels, columns=expected_labels, fill_value=0)
    rows: list[dict[str, str | float | int]] = []
    for lbl in expected_labels:
        row = ctab_counts.loc[lbl]
        total = int(row.sum())
        if total <= 0:
            rows.append(
                {
                    "uploaded_label": lbl,
                    "rows_with_label": 0,
                    "top_old_pattern": "no_rows",
                    "top_pattern_match_pct": np.nan,
                    "declared_label_match_pct": np.nan,
                    "quality_status": "no_rows",
                    "status_label": "No Rows",
                    "interpretation": "No rows with this label in uploaded data.",
                }
            )
            continue

        best_old = str(row.idxmax())
        best_cnt = int(row.max())
        same_cnt = int(row.get(lbl, 0))
        best_pct = float((best_cnt / total) * 100.0)
        same_pct = float((same_cnt / total) * 100.0)
        if best_old == lbl and same_pct >= 85:
            status = "stable"
            status_label = "Good Match"
            interpretation = "Most rows map to the same old label pattern."
        elif best_old == lbl and same_pct >= 60:
            status = "watch"
            status_label = "Partial Match"
            interpretation = "Same label is still top match, but consistency is moderate."
        else:
            status = "review"
            status_label = "Shifted/Review"
            interpretation = f"Rows map more to `{best_old}` than to the same label pattern."

        rows.append(
            {
                "uploaded_label": lbl,
                "rows_with_label": total,
                "top_old_pattern": best_old,
                "top_pattern_match_pct": best_pct,
                "declared_label_match_pct": same_pct,
                "quality_status": status,
                "status_label": status_label,
                "interpretation": interpretation,
            }
        )

    return pd.DataFrame(rows, columns=cols)


def render_rnd_method_notes(section_key: str) -> None:
    with st.expander(f"Method used in {section_key}", expanded=False):
        st.markdown("- Standardization: all shared numeric features are converted to z-scores using the reference dataset mean and std.")
        st.markdown("- Label centroid comparison: each label is represented by its mean feature vector (centroid).")
        st.markdown("- Distance formula: Euclidean distance between centroids or between each row and the nearest old centroid.")
        st.markdown("- Match score formula: `100 / (1 + distance)` so closer patterns produce higher percentages.")
        st.markdown("- Row-level mismatch check: each uploaded row is mapped to the nearest old-label centroid.")
        st.markdown("- Drift formula: `abs(mean_z_new - mean_z_old)` per feature, measured in sigma units.")
        st.markdown("- Top separating features: ANOVA F-score across labels.")
        st.markdown("- PCA plot: `StandardScaler + PCA(n_components=2)` for quick visual separation only.")


def render_rnd_self_diagnostics(title: str, dataset_name: str, df: pd.DataFrame, use_mapping: bool) -> None:
    st.markdown(f"### {title}")
    st.caption(f"Self-diagnostics for `{dataset_name}`. This checks how clearly the uploaded dataset separates its own labels.")

    if TARGET_COLUMN not in df.columns:
        st.warning(f"Self-diagnostics skipped because `{TARGET_COLUMN}` is not present.")
        return

    local_df = df.copy()
    if use_mapping:
        local_df[TARGET_COLUMN] = local_df[TARGET_COLUMN].apply(map_label_name)

    X, y, time_cols = prepare_numeric_frame(local_df, TARGET_COLUMN)
    if X.empty or y.empty:
        st.warning("Self-diagnostics skipped because no usable numeric feature columns were found.")
        return

    render_rnd_method_notes(f"{title} / {dataset_name}")

    dist_df, _, sep_summary = baseline_label_separation(X, y)
    match_df = (100.0 / (1.0 + dist_df)).clip(0.0, 100.0) if not dist_df.empty else pd.DataFrame()
    top_feats = top_separating_features(X, y, top_n=15)
    pca_df = pca_projection(X, y)
    label_counts = (
        y.astype(str).value_counts().rename_axis("label").reset_index(name="rows")
        if not y.empty
        else pd.DataFrame(columns=["label", "rows"])
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Rows", f"{len(X):,}")
    s2.metric("Labels", int(y.nunique()))
    avg_dist = float(sep_summary.get("avg_distance", np.nan))
    s3.metric("Avg inter-label distance", f"{avg_dist:.2f}" if pd.notna(avg_dist) else "NA")
    closest_pair = sep_summary.get("closest_pair")
    s4.metric("Closest pair", f"{closest_pair[0]} vs {closest_pair[1]}" if closest_pair else "NA")
    if time_cols:
        st.caption(f"Ignored time/date columns in this self-check: {time_cols}")

    diag_cols = st.columns(2)
    if not match_df.empty:
        fig_match = px.imshow(
            match_df,
            text_auto=".2f",
            color_continuous_scale="YlOrRd",
            title=f"Self label-to-label match score [%] - {dataset_name}",
        )
        diag_cols[0].plotly_chart(fig_match, use_container_width=True)
    if not label_counts.empty:
        fig_counts = px.bar(
            label_counts,
            x="label",
            y="rows",
            color="label",
            title=f"Label distribution - {dataset_name}",
        )
        fig_counts.update_layout(showlegend=False)
        diag_cols[1].plotly_chart(fig_counts, use_container_width=True)

    if not pca_df.empty:
        fig_pca = px.scatter(
            pca_df,
            x="pc1",
            y="pc2",
            color="label",
            title=f"PCA label separation view - {dataset_name}",
            opacity=0.65,
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    if not top_feats.empty:
        st.markdown("#### Top features separating labels in this dataset")
        st.dataframe(top_feats, use_container_width=True, hide_index=True)


def render_rnd_pairwise(
    title: str,
    old_name: str,
    old_df: pd.DataFrame,
    new_name: str,
    new_df: pd.DataFrame,
    use_mapping: bool,
) -> dict[str, float | str | None]:
    st.markdown(f"### {title}")
    st.caption(f"Reference: `{old_name}` | Candidate: `{new_name}`")
    render_rnd_method_notes(title)

    if TARGET_COLUMN not in old_df.columns:
        st.error(f"Reference dataset missing `{TARGET_COLUMN}`.")
        return {}
    if TARGET_COLUMN not in new_df.columns:
        st.warning("Candidate dataset has no label column; label-to-label checks are skipped.")
        tmp = new_df.copy()
        tmp[TARGET_COLUMN] = "unknown"
        new_df = tmp

    old_local = old_df.copy()
    new_local = new_df.copy()
    if use_mapping:
        old_local[TARGET_COLUMN] = old_local[TARGET_COLUMN].apply(map_label_name)
        new_local[TARGET_COLUMN] = new_local[TARGET_COLUMN].apply(map_label_name)

    old_X, old_y, old_time_cols = prepare_numeric_frame(old_local, TARGET_COLUMN)
    new_X, new_y, new_time_cols = prepare_numeric_frame(new_local, TARGET_COLUMN)
    if old_time_cols:
        st.caption(f"Ignored time/date columns in reference: {old_time_cols}")
    if new_time_cols:
        st.caption(f"Ignored time/date columns in candidate: {new_time_cols}")

    sim_df, dist_df = old_new_label_similarity(old_X, old_y, new_X, new_y)
    if sim_df.empty:
        st.warning("No common usable features between these datasets.")
        return {}

    expected_labels = order_labels_for_display(list(set(old_y.astype(str)).union(set(new_y.astype(str)))))
    closeness_df = (100.0 / (1.0 + dist_df)).clip(0.0, 100.0)

    continuity = same_label_continuity_table(sim_df, dist_df)
    continuity_rate = float(continuity["same_label_is_best"].mean()) if not continuity.empty else np.nan

    consistency_df, consistency_summary = label_consistency_check(old_X, old_y, new_X, new_y)
    mismatch_rate = float(consistency_summary["mismatch_rate"]) if "mismatch_rate" in consistency_summary else np.nan
    label_summary = build_label_alignment_summary(consistency_df, expected_labels)

    mtx = pd.DataFrame()
    if not consistency_df.empty and "given_label" in consistency_df.columns:
        mtx = mismatch_matrix(
            consistency_df,
            expected_given_labels=expected_labels,
            expected_matched_labels=expected_labels,
        )

    drift_df, drift_summary = old_vs_new_drift(old_X, new_X)
    avg_shift = float(drift_summary.get("avg_shift", np.nan))
    high_drift_count = int(drift_summary.get("high_drift_count", 0))
    shared_features = int(drift_summary.get("shared_features", 0))
    high_drift_ratio = (high_drift_count / shared_features) if shared_features > 0 else np.nan

    row_same_match_rate = float((~consistency_df["is_label_mismatch"]).mean()) if "is_label_mismatch" in consistency_df else np.nan
    stable_labels_rate = (
        float((label_summary["quality_status"] == "stable").mean()) if not label_summary.empty else np.nan
    )
    risk = rnd_risk_level(
        continuity_rate=continuity_rate if pd.notna(continuity_rate) else None,
        mismatch_rate=mismatch_rate if pd.notna(mismatch_rate) else None,
        avg_shift=avg_shift if pd.notna(avg_shift) else None,
        high_drift_ratio=high_drift_ratio if pd.notna(high_drift_ratio) else None,
    )

    quick_tab, detail_tab = st.tabs(["Quick Summary", "Detailed Diagnostics"])
    with quick_tab:
        st.caption("All match percentages: higher is better.")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Overall Same-Label Match", f"{row_same_match_rate:.2%}" if pd.notna(row_same_match_rate) else "NA")
        q2.metric("Centroid Label Stability", f"{continuity_rate:.2%}" if pd.notna(continuity_rate) else "NA")
        q3.metric("Stable Labels", f"{stable_labels_rate:.2%}" if pd.notna(stable_labels_rate) else "NA")
        q4.metric("Average Drift (sigma)", f"{avg_shift:.2f}" if pd.notna(avg_shift) else "NA")
        st.info(
            "Simple rule: if `Most Similar Old Label` equals `Uploaded Label` and percentages are high, "
            "the label behavior is stable. If different, pattern has shifted."
        )

        if not label_summary.empty:
            st.markdown("#### Label-by-Label Health")
            show_cols = [
                "uploaded_label",
                "rows_with_label",
                "top_old_pattern",
                "top_pattern_match_pct",
                "declared_label_match_pct",
                "status_label",
                "interpretation",
            ]
            quick_label_df = label_summary[show_cols].copy()
            for col in ["top_pattern_match_pct", "declared_label_match_pct"]:
                quick_label_df[col] = quick_label_df[col].apply(lambda v: "-" if pd.isna(v) else f"{v:.2f}%")
            quick_label_df = quick_label_df.rename(
                columns={
                    "uploaded_label": "Uploaded Label",
                    "rows_with_label": "Rows",
                    "top_old_pattern": "Most Similar Old Label",
                    "top_pattern_match_pct": "Most Similar Match (%)",
                    "declared_label_match_pct": "Same Label Match (%)",
                    "status_label": "Status",
                    "interpretation": "Interpretation",
                }
            )
            st.dataframe(quick_label_df, use_container_width=True, hide_index=True)

        if not mtx.empty:
            mtx_pct = mtx * 100.0
            mtx_fig = px.imshow(
                mtx_pct,
                text_auto=".2f",
                color_continuous_scale="Blues",
                title="Given new label (rows) vs Matched old pattern (columns) [%]",
            )
            st.plotly_chart(mtx_fig, use_container_width=True)

        confusion_cases = pd.DataFrame()
        if not label_summary.empty:
            confusion_cases = label_summary[
                (label_summary["quality_status"] == "review")
                & (label_summary["rows_with_label"] > 0)
                & (label_summary["top_old_pattern"] != label_summary["uploaded_label"])
            ]
        if not confusion_cases.empty:
            st.warning(
                "Some labels are mapping more strongly to a different old pattern. "
                "Check the table above and Detailed Diagnostics."
            )
            st.dataframe(confusion_cases, use_container_width=True, hide_index=True)

        if risk == "high_risk":
            st.error("R&D Risk: HIGH. Review label quality and drift before training.")
        elif risk == "medium_risk":
            st.warning("R&D Risk: MEDIUM. Training is possible but review mismatch/drift.")
        else:
            st.success("R&D Risk: LOW. Data alignment looks acceptable.")

    with detail_tab:
        closeness_fig = px.imshow(
            closeness_df,
            text_auto=".2f",
            color_continuous_scale="YlOrRd",
            title="Old label (rows) vs New label (columns): Centroid match score [%]",
        )
        st.plotly_chart(closeness_fig, use_container_width=True)

        st.markdown("#### Same Label Continuity (Centroid-based)")
        st.caption(
            "This is prototype-level (label centroid) logic. "
            "It can differ from row-level mapping when one label has mixed behavior."
        )
        continuity_view = continuity.copy()
        if not continuity_view.empty:
            for col in ["centroid_same_label_match_pct", "centroid_top_pattern_match_pct"]:
                if col in continuity_view.columns:
                    continuity_view[col] = continuity_view[col].apply(lambda v: "-" if pd.isna(v) else f"{v:.2f}%")
            if "centroid_distance_gap" in continuity_view.columns:
                continuity_view["centroid_distance_gap"] = continuity_view["centroid_distance_gap"].round(2)
            continuity_view = continuity_view.rename(
                columns={
                    "label": "Label",
                    "centroid_top_old_pattern": "Centroid Best Old Label",
                    "centroid_same_label_match_pct": "Centroid Same Label Match (%)",
                    "centroid_top_pattern_match_pct": "Centroid Best Match (%)",
                    "centroid_distance_gap": "Centroid Distance Gap",
                    "continuity_status": "Status",
                }
            )
        st.dataframe(continuity_view, use_container_width=True, hide_index=True)

        if {"is_label_mismatch", "match_margin"}.issubset(consistency_df.columns):
            suspicious = consistency_df[
                (consistency_df["is_label_mismatch"] == True) & (consistency_df["match_margin"] >= 0.2)
            ]
        else:
            suspicious = pd.DataFrame()
        st.markdown("#### High-Confidence Mismatch Rows")
        st.dataframe(suspicious.head(200), use_container_width=True, hide_index=True)

        if not drift_df.empty:
            drift_fig = px.bar(
                drift_df.head(20),
                x="feature",
                y="mean_shift_sigma",
                color="drift_level",
                title="Top Drift Features",
            )
            st.plotly_chart(drift_fig, use_container_width=True)

        label_shift_df = labelwise_feature_shift(old_X, old_y, new_X, new_y, top_n_per_label=12)
        if not label_shift_df.empty:
            st.markdown("#### Where Pattern Changed (Label-wise)")
            pair_key = str(abs(hash((title, old_name, new_name))))
            label_options = order_labels_for_display(label_shift_df["label"].astype(str).unique().tolist())
            selected_label = st.selectbox(
                "Select label to inspect feature-level change",
                label_options,
                key=f"rnd_shift_label_{pair_key}",
            )
            selected_shift = (
                label_shift_df[label_shift_df["label"].astype(str) == str(selected_label)]
                .sort_values("shift_sigma", ascending=False)
                .reset_index(drop=True)
            )
            if not selected_shift.empty:
                shift_fig = px.bar(
                    selected_shift.head(12),
                    x="feature",
                    y="shift_sigma",
                    color="shift_level",
                    title=f"Top changed features for label: {selected_label}",
                    hover_data=["old_mean_z", "new_mean_z"],
                )
                st.plotly_chart(shift_fig, use_container_width=True)
                st.dataframe(selected_shift, use_container_width=True, hide_index=True)

            overall_shift = (
                label_shift_df.groupby("feature", as_index=False)["shift_sigma"]
                .mean()
                .sort_values("shift_sigma", ascending=False)
            )
            st.markdown("##### Overall Features Changing Most Across Labels")
            st.dataframe(overall_shift.head(20), use_container_width=True, hide_index=True)

        dist_comp = label_distribution_comparison(old_y, new_y)
        st.markdown("#### Label Distribution Shift")
        st.dataframe(dist_comp, use_container_width=True, hide_index=True)

    return {
        "continuity_rate": continuity_rate if pd.notna(continuity_rate) else None,
        "mismatch_rate": mismatch_rate if pd.notna(mismatch_rate) else None,
        "avg_shift": avg_shift if pd.notna(avg_shift) else None,
        "high_drift_ratio": high_drift_ratio if pd.notna(high_drift_ratio) else None,
        "risk": risk,
    }


def prepare_train_df(df: pd.DataFrame, use_mapping: bool) -> pd.DataFrame:
    out = df.copy()
    if use_mapping and TARGET_COLUMN in out.columns:
        out[TARGET_COLUMN] = out[TARGET_COLUMN].apply(map_label_name)
    return out


def run_scenario(
    train_df: pd.DataFrame,
    user_id: str,
    dataset_name: str,
    dataset_id: str | None,
    scenario: str,
    normal_label: str,
    selected_models: list[str],
    test_size: float,
    run_cross_validation: bool,
    cv_folds: int,
    tf_epochs: int,
    tf_batch_size: int,
    model_params: dict[str, dict] | None = None,
    unsupervised_params: dict | None = None,
    unsupervised_model: str = "isolation_forest",
    progress_callback: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    config = TrainingConfig(
        dataset_name=dataset_name,
        dataset_id=dataset_id,
        target_column=TARGET_COLUMN,
        scenario=scenario,
        normal_label=normal_label,
        selected_models=selected_models,
        test_size=test_size,
        run_cross_validation=run_cross_validation,
        cv_folds=cv_folds,
        tf_epochs=tf_epochs,
        tf_batch_size=tf_batch_size,
        model_params=model_params,
        unsupervised_params=unsupervised_params,
        unsupervised_model=unsupervised_model,
    )
    is_unsupervised = str(scenario).startswith("unsupervised_") or str(scenario) == "unsupervised_isolation_forest"
    if not is_unsupervised:
        leaderboard, _ = train_supervised(train_df, config, user_id=user_id, progress_callback=progress_callback)
        return leaderboard
    return train_unsupervised(train_df, config, user_id=user_id, progress_callback=progress_callback)


def plot_metric_views(title: str, leaderboard: pd.DataFrame) -> None:
    board = leaderboard.copy()
    if "model_name" in board.columns:
        board["model_display"] = board["model_name"].apply(pretty_model_name)

    st.markdown(f"### {title}")
    display_cols = [
        c
        for c in [
            "model_display",
            "model_group",
            "accuracy",
            "f1_macro",
            "train_f1_macro",
            "generalization_gap",
            "cv_f1_mean",
            "cv_f1_std",
            "fit_health",
            "total_rows",
            "train_rows",
            "test_rows",
            "dropped_rows",
            "feature_count",
            "ignored_time_column_count",
            "predicted_anomaly_ratio",
            "fit_seconds",
            "total_seconds",
            "artifact_path",
        ]
        if c in board.columns
    ]
    st.dataframe(board[display_cols] if display_cols else board, use_container_width=True, hide_index=True)
    if board.empty:
        return

    k1, k2, k3, k4 = st.columns(4)
    best_row = board.iloc[0]
    k1.metric("Best F1", f"{float(best_row['f1_macro']):.2f}")
    if "generalization_gap" in board.columns and board["generalization_gap"].notna().any():
        k2.metric("Avg train-test gap", f"{float(board['generalization_gap'].fillna(0).mean()):.2f}")
    else:
        k2.metric("Avg train-test gap", "NA")
    if "cv_f1_std" in board.columns and board["cv_f1_std"].notna().any():
        k3.metric("Avg CV instability", f"{float(board['cv_f1_std'].fillna(0).mean()):.2f}")
    else:
        k3.metric("Avg CV instability", "NA")
    healthy_count = int((board.get("fit_health", pd.Series(dtype=object)).astype(str) == "healthy").sum())
    k4.metric("Healthy models", f"{healthy_count}/{len(board)}")

    if "dropped_rows" in board.columns:
        max_drop = int(pd.to_numeric(board["dropped_rows"], errors="coerce").fillna(0).max())
        st.caption(
            f"Preprocessing note: numeric missing values are imputed, not dropped. "
            f"Maximum row loss reported in this run: {max_drop}."
        )

    bar = px.bar(board, x="model_display", y="f1_macro", color="model_group" if "model_group" in board.columns else None)
    bar.update_layout(title=f"F1 Macro Comparison - {title}", height=360)
    st.plotly_chart(bar, use_container_width=True)

    heat_source = board[["model_display", *[m for m in METRIC_COLUMNS if m in board.columns]]].set_index("model_display")
    heat = px.imshow(
        heat_source,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="YlGnBu",
        title=f"Metrics Heatmap - {title}",
    )
    heat.update_layout(height=400)
    st.plotly_chart(heat, use_container_width=True)

    if {"train_f1_macro", "f1_macro"}.issubset(board.columns):
        scatter = px.scatter(
            board,
            x="train_f1_macro",
            y="f1_macro",
            color="fit_health" if "fit_health" in board.columns else None,
            text="model_display",
            title=f"Train vs Test F1 - {title}",
        )
        scatter.update_traces(textposition="top center")
        scatter.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=1,
            y1=1,
            line=dict(color="#64748b", dash="dash"),
        )
        scatter.update_layout(height=420, xaxis_title="Train F1", yaxis_title="Test F1")
        st.plotly_chart(scatter, use_container_width=True)

    diag_cols = st.columns(2)
    if "generalization_gap" in board.columns and board["generalization_gap"].notna().any():
        gap_fig = px.bar(
            board,
            x="model_display",
            y="generalization_gap",
            color="fit_health" if "fit_health" in board.columns else None,
            title=f"Generalization Gap (Train F1 - Test F1) - {title}",
        )
        gap_fig.update_layout(height=360, xaxis_title="Model", yaxis_title="Gap")
        diag_cols[0].plotly_chart(gap_fig, use_container_width=True)
    if "cv_f1_std" in board.columns and board["cv_f1_std"].notna().any():
        cv_fig = px.bar(
            board,
            x="model_display",
            y="cv_f1_std",
            color="fit_health" if "fit_health" in board.columns else None,
            title=f"Cross-Validation Stability (lower is better) - {title}",
        )
        cv_fig.update_layout(height=360, xaxis_title="Model", yaxis_title="CV F1 Std")
        diag_cols[1].plotly_chart(cv_fig, use_container_width=True)

    if "predicted_anomaly_ratio" in board.columns and board["predicted_anomaly_ratio"].notna().any():
        anomaly_fig = px.bar(
            board,
            x="model_display",
            y="predicted_anomaly_ratio",
            color="fit_health" if "fit_health" in board.columns else None,
            title=f"Predicted Anomaly Ratio During Unsupervised Evaluation - {title}",
        )
        anomaly_fig.update_layout(height=340, xaxis_title="Model", yaxis_title="Anomaly Ratio")
        st.plotly_chart(anomaly_fig, use_container_width=True)

    best = board.iloc[0]
    st.info(
        f"Best model in {title}: {pretty_model_name(best['model_name'])} "
        f"(F1 macro: {best['f1_macro']:.2f}, fit health: {best.get('fit_health', 'NA')})"
    )
    if "fit_health" in board.columns:
        health_counts = board["fit_health"].value_counts().to_dict()
        st.caption(
            "Fit health summary: "
            + ", ".join(f"{k}={v}" for k, v in health_counts.items())
        )


def show_best_by_category(report_df: pd.DataFrame) -> None:
    if report_df.empty:
        return
    st.markdown("### Best Model by Category")

    cards: list[tuple[str, pd.Series]] = []
    sup = report_df[report_df.get("model_group", "") == "supervised"]
    if not sup.empty:
        cards.append(("Supervised", sup.iloc[0]))
    neu = report_df[report_df.get("model_group", "") == "neural_network"]
    if not neu.empty:
        cards.append(("Neural Network", neu.iloc[0]))
    uns = report_df[report_df.get("model_group", "") == "unsupervised"]
    if not uns.empty:
        cards.append(("Unsupervised", uns.iloc[0]))

    cols = st.columns(max(len(cards), 1))
    for idx, (name, row) in enumerate(cards):
        cols[idx].metric(
            label=name,
            value=pretty_model_name(str(row["model_name"])),
            delta=f"F1 {float(row['f1_macro']):.2f}",
        )


def combined_report(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for scenario_name, board in results.items():
        if board.empty:
            continue
        tmp = board.copy()
        tmp.insert(0, "scenario_name", scenario_name)
        frames.append(tmp)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(by="f1_macro", ascending=False)


def show_txt_converter(user_id: str) -> None:
    st.subheader("TXT Converter")
    st.caption(
        "Convert vibration TXT logs into 19-parameter CSV, select time windows, add labels, "
        "merge files, and register datasets directly."
    )

    prefix = st.text_input("Output file prefix (optional)", value="", key="txt_prefix")
    uploaded_txt = st.file_uploader(
        "Upload vibration TXT file(s)",
        type=["txt"],
        accept_multiple_files=True,
        key="txt_converter_upload",
    )
    if not uploaded_txt:
        st.info("Upload one or more TXT files to start conversion.")
        return

    label_options = [f"{code} - {name}" for code, name in DEFAULT_LABEL_MAP.items()]
    all_19: list[pd.DataFrame] = []

    for idx, txt_file in enumerate(uploaded_txt):
        st.markdown("---")
        st.markdown(f"### {txt_file.name}")

        raw_text = txt_file.getvalue().decode("utf-8", errors="ignore")
        parsed = parse_vibration_text(raw_text)
        if parsed.empty:
            st.error("No vibration rows could be parsed from this TXT file.")
            continue

        df_19 = reorder_columns_19(parsed)
        dt_series = to_datetime_series(df_19["Time"])
        valid_time_mask = dt_series.notna()
        if valid_time_mask.sum() == 0:
            st.error("No valid timestamps found after parsing. Check TXT time format.")
            continue

        df_19 = df_19.loc[valid_time_mask].reset_index(drop=True)
        dt_series = dt_series.loc[valid_time_mask].reset_index(drop=True)
        tmin = dt_series.min().to_pydatetime()
        tmax = dt_series.max().to_pydatetime()

        method = st.radio(
            "Time range selection",
            ["Slider", "Date/Time"],
            horizontal=True,
            key=f"txt_time_method_{idx}",
        )

        if method == "Slider":
            s_idx, e_idx = st.slider(
                "Select sample index range",
                min_value=0,
                max_value=max(len(df_19) - 1, 0),
                value=(0, max(len(df_19) - 1, 0)),
                key=f"txt_range_slider_{idx}",
            )
            start = dt_series.iloc[s_idx].to_pydatetime()
            end = dt_series.iloc[e_idx].to_pydatetime()
            st.caption(f"Selected range: {start:%d/%m/%Y %H:%M:%S} -> {end:%d/%m/%Y %H:%M:%S}")
        else:
            c1, c2 = st.columns(2)
            with c1:
                start_date = st.date_input(
                    "Start date",
                    value=tmin.date(),
                    min_value=tmin.date(),
                    max_value=tmax.date(),
                    key=f"txt_start_date_{idx}",
                )
                start_time = st.time_input("Start time", value=tmin.time(), key=f"txt_start_time_{idx}")
            with c2:
                end_date = st.date_input(
                    "End date",
                    value=tmax.date(),
                    min_value=tmin.date(),
                    max_value=tmax.date(),
                    key=f"txt_end_date_{idx}",
                )
                end_time = st.time_input("End time", value=tmax.time(), key=f"txt_end_time_{idx}")
            start = datetime.combine(start_date, start_time)
            end = datetime.combine(end_date, end_time)
            if start > end:
                st.warning("Start is after end; using full available range for this file.")
                start, end = tmin, tmax

        df_19 = filter_time_window(df_19, start=start, end=end)
        if df_19.empty:
            st.warning("No rows remained after applying the selected time range.")
            continue

        add_label = st.checkbox("Add Label column", value=False, key=f"txt_add_label_{idx}")
        if add_label:
            selected_label = st.selectbox("Select label", label_options, key=f"txt_label_select_{idx}")
            label_code = int(str(selected_label).split("-", 1)[0].strip())
            df_19["Label"] = label_code

        m1, m2, m3 = st.columns(3)
        m1.metric("Rows after filter", len(df_19))
        m2.metric("Columns", df_19.shape[1])
        m3.metric("Has label", "Yes" if "Label" in df_19.columns else "No")

        parameter_cols = [c for c in [f"Parameter-{i}" for i in range(1, 20)] if c in df_19.columns]
        chart_cols = [
            ("Parameter Trends (1-3)", parameter_cols[0:3]),
            ("Parameter Trends (4-6)", parameter_cols[3:6]),
            ("Parameter Trends (7-9)", parameter_cols[6:9]),
        ]
        c1, c2, c3 = st.columns(3)
        for chart_col, (title, cols) in zip([c1, c2, c3], chart_cols):
            usable = [col for col in cols if col in df_19.columns]
            with chart_col:
                if usable:
                    fig = px.line(df_19.reset_index(drop=True), y=usable, title=title)
                    fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info(f"No data for {title.lower()}.")

        st.markdown("#### 19-Parameter Preview")
        st.dataframe(df_19, use_container_width=True, height=260)

        base_name = Path(txt_file.name).stem
        out_base = f"{prefix.strip()}_{base_name}" if prefix.strip() else base_name
        out_19 = f"{out_base}_19.csv"

        st.download_button(
            "Download 19-Parameter CSV",
            data=df_19.to_csv(index=False).encode("utf-8"),
            file_name=out_19,
            mime="text/csv",
            key=f"txt_dl_19_{idx}",
        )

        ds_name_19 = st.text_input("Register name (19-parameter)", value=f"{out_base}_19", key=f"txt_reg_name19_{idx}")
        if st.button("Register 19-Parameter Dataset", key=f"txt_reg_btn19_{idx}"):
            entry = register_dataset(ds_name_19, out_19, df_19, user_id=user_id)
            st.success(f"Registered: {dataset_label(entry)}")
            write_activity_log(
                user_id,
                "dataset",
                "register_dataset_from_txt",
                "Registered dataset from TXT converter.",
                target_type="dataset",
                target_name=str(entry.get("display_name", entry.get("name", ds_name_19))),
                details={
                    "dataset_id": entry.get("dataset_id"),
                    "source_filename": txt_file.name,
                    "rows": int(entry.get("rows", 0)),
                    "columns": int(entry.get("columns", 0)),
                },
            )

        all_19.append(df_19)

    if not all_19:
        return

    st.markdown("---")
    st.markdown("### Merged Output (All Processed TXT Files)")
    merged_19 = pd.concat(all_19, ignore_index=True)

    mc1, mc2 = st.columns(2)
    mc1.metric("Files processed", len(all_19))
    mc2.metric("Merged rows (19-parameter)", len(merged_19))

    merged_prefix = f"{prefix.strip()}_" if prefix.strip() else ""
    merged_name_19 = f"{merged_prefix}Merged_Data_19.csv"

    st.download_button(
        "Download Merged 19-Parameter CSV",
        data=merged_19.to_csv(index=False).encode("utf-8"),
        file_name=merged_name_19,
        mime="text/csv",
        key="txt_merged_dl_19",
    )

    merged_reg_name_19 = st.text_input(
        "Merged register name (19-parameter)",
        value=f"{prefix.strip() or 'txt'}_merged_19",
        key="txt_merged_reg_name_19",
    )
    if st.button("Register Merged 19-Parameter Dataset", key="txt_merged_reg_btn_19"):
        entry = register_dataset(merged_reg_name_19, merged_name_19, merged_19, user_id=user_id)
        st.success(f"Registered: {dataset_label(entry)}")
        write_activity_log(
            user_id,
            "dataset",
            "register_merged_dataset_from_txt",
            "Registered merged dataset from TXT converter.",
            target_type="dataset",
            target_name=str(entry.get("display_name", entry.get("name", merged_reg_name_19))),
            details={
                "dataset_id": entry.get("dataset_id"),
                "source_filename": merged_name_19,
                "rows": int(entry.get("rows", 0)),
                "columns": int(entry.get("columns", 0)),
                "files_merged": int(len(all_19)),
            },
        )


def show_download_center(user_id: str) -> None:
    st.subheader("Download Center")
    st.caption("Download registered datasets, saved model artifacts, training reports, and operational diagnostics reports.")
    st.info(f"Download location (browser/WebView default): `{Path.home() / 'Downloads'}`")

    datasets = list_datasets(user_id)
    st.markdown("### Datasets")
    if datasets:
        c1, c2 = st.columns([2, 1])
        ds_sort_by = c1.selectbox(
            "Sort datasets by",
            ["registered_at", "rows", "name", "version"],
            index=0,
            key="dl_ds_sort",
        )
        ds_asc = c2.checkbox("Ascending", value=False, key="dl_ds_asc")
        sorted_datasets = sort_dataset_entries(datasets, sort_by=ds_sort_by, ascending=ds_asc)

        for i, ds in enumerate(sorted_datasets):
            path = Path(ds["file_path"])
            cols = st.columns([3, 2, 1])
            cols[0].write(dataset_label(ds))
            cols[1].write(path.name)
            if path.exists():
                cols[2].download_button(
                    "Download",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime="text/csv",
                    key=f"ds_dl_{i}",
                )
    else:
        st.info("No datasets registered.")

    st.markdown("### Model Artifacts")
    artifacts = list_artifacts(user_id)
    registry_df = build_model_registry(artifacts, datasets, user_id)
    if not registry_df.empty:
        dl_df = registry_df.copy()
        dl_df["model_display"] = dl_df.apply(
            lambda r: display_model_name(str(r["model_name"]), r.get("custom_name")),
            axis=1,
        )
        c1, c2, c3 = st.columns([2, 1, 1])
        model_sort_by = c1.selectbox(
            "Sort models by",
            ["created_at_dt", "accuracy", "f1_macro", "dataset_name", "model_display", "model_source"],
            index=0,
            key="dl_model_sort",
        )
        model_sort_asc = c2.checkbox("Ascending", value=False, key="dl_model_asc")
        model_source_filter = c3.selectbox(
            "Model source",
            ["all", "trained", "imported"],
            index=0,
            key="dl_model_source_filter",
        )
        if model_source_filter != "all":
            dl_df = dl_df[dl_df["model_source"] == model_source_filter]
        dl_df = dl_df.sort_values(by=model_sort_by, ascending=model_sort_asc, na_position="last").reset_index(drop=True)
        if dl_df.empty:
            st.info("No models available for selected source filter.")
            return

        for i, row in dl_df.iterrows():
            path = Path(str(row["artifact_path"]))
            if not path.exists():
                continue
            cols = st.columns([3, 2, 1])
            cols[0].write(f"{row['model_display']} | {row['model_id']} | {row['model_source']}")
            cols[1].write(f"{row['dataset_name']} | {path.name}")
            cols[2].download_button(
                "Download",
                data=path.read_bytes(),
                file_name=path.name,
                mime="application/octet-stream",
                key=f"model_dl_{i}",
            )

        st.markdown("#### Manage Model Artifacts")
        manage_options = {
            (
                f"{r['model_id']} | {r['model_display']} | ds={r['dataset_name']} "
                f"| {str(r['created_at'])[:19]}"
            ): str(r["artifact_path"])
            for _, r in dl_df.iterrows()
        }
        manage_label = st.selectbox(
            "Select model to rename/delete",
            list(manage_options.keys()),
            key="dl_manage_model_select",
        )
        manage_path = manage_options[manage_label]
        manage_row = dl_df[dl_df["artifact_path"] == manage_path].iloc[0]
        rename_value = st.text_input(
            "New model display name",
            value=str(manage_row.get("model_display", "")),
            key="dl_rename_model_name",
        )
        m1, m2 = st.columns(2)
        if m1.button("Rename Model", key="dl_rename_model_btn"):
            ok, msg = rename_artifact_display_name(manage_path, rename_value)
            if ok:
                write_activity_log(
                    user_id,
                    "model",
                    "rename_model",
                    "Renamed model from Download Center.",
                    target_type="model",
                    target_name=str(manage_row.get("model_id", Path(manage_path).name)),
                    details={"new_display_name": rename_value, "dataset_name": manage_row.get("dataset_name")},
                )
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

        confirm_delete = st.checkbox(
            "Confirm delete selected model artifact",
            value=False,
            key="dl_delete_model_confirm",
        )
        if m2.button("Delete Model", key="dl_delete_model_btn", disabled=not confirm_delete):
            ok, msg = delete_artifact(manage_path)
            if ok:
                write_activity_log(
                    user_id,
                    "model",
                    "delete_model",
                    "Deleted model from Download Center.",
                    target_type="model",
                    target_name=str(manage_row.get("model_id", Path(manage_path).name)),
                    details={"dataset_name": manage_row.get("dataset_name"), "artifact_path": manage_path},
                )
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
    else:
        st.info("No model artifacts available.")

    st.markdown("### Operational Diagnostics Reports")
    logs_df = load_activity_logs(user_id)
    if logs_df.empty:
        st.info("No operational diagnostics logs available yet.")
    else:
        ops_rows: list[dict[str, str | float]] = []
        for _, row in logs_df.iterrows():
            action = str(row.get("action", ""))
            if action not in {"single_analysis", "fleet_analysis"}:
                continue
            details = row.get("details", {})
            if not isinstance(details, dict):
                details = {}

            if action == "single_analysis":
                ops_rows.append(
                    {
                        "created_at": str(row.get("created_at", "")),
                        "mode": "single",
                        "model": str(row.get("target_name", "")),
                        "pump": str(details.get("pump_id", "single_pump")),
                        "dominant_fault": str(details.get("dominant_fault", "NA")),
                        "dominant_feature": str(details.get("dominant_feature", "NA")),
                        "dominance_score": float(pd.to_numeric(details.get("dominance_score", np.nan), errors="coerce")),
                        "health_index": float(pd.to_numeric(details.get("health_index", np.nan), errors="coerce")),
                        "uploaded_file": str(details.get("uploaded_file", "")),
                    }
                )
            else:
                dom_feat_map = details.get("dominant_feature_by_pump", {})
                dom_fault_map = details.get("dominant_fault_by_pump", {})
                health_map = details.get("health_by_pump", {})
                if isinstance(dom_feat_map, dict) and dom_feat_map:
                    for pump_name, dom_feat in dom_feat_map.items():
                        ops_rows.append(
                            {
                                "created_at": str(row.get("created_at", "")),
                                "mode": "fleet",
                                "model": str(row.get("target_name", "")),
                                "pump": str(pump_name),
                                "dominant_fault": str(dom_fault_map.get(str(pump_name), "NA")) if isinstance(dom_fault_map, dict) else "NA",
                                "dominant_feature": str(dom_feat),
                                "dominance_score": np.nan,
                                "health_index": float(pd.to_numeric(health_map.get(str(pump_name), np.nan), errors="coerce"))
                                if isinstance(health_map, dict) else np.nan,
                                "uploaded_file": "",
                            }
                        )

        if not ops_rows:
            st.info("No operational dominant-feature records found yet.")
        else:
            ops_df = pd.DataFrame(ops_rows).sort_values(by="created_at", ascending=False).reset_index(drop=True)
            st.dataframe(ops_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Operational Dominant-Feature Report (CSV)",
                data=ops_df.to_csv(index=False).encode("utf-8"),
                file_name=f"operational_dominant_feature_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="dl_ops_dominant_feature_csv",
            )


def show_super_training_page(user_id: str) -> None:
    st.subheader("Super Training Workspace")
    st.caption("Separate high-compute workspace for 63 label-combination model training.")
    st.warning(
        "Super Training can heavily use CPU/GPU and memory. This can slow your computer during runs."
    )
    allow_super = st.checkbox(
        "I understand and allow high-compute Super Training on this device.",
        value=False,
        key="super_confirm_access",
    )
    if not allow_super:
        st.info("Enable permission checkbox above to continue.")
        return

    ensure_super_training_dirs(user_id)
    tabs = st.tabs(
        [
            "Why Super Training",
            "Super Data Registry",
            "Super R&D",
            "Train 63 Combinations",
            "Super Model Registry",
            "Super Operational Compare",
            "Super Inference",
            "Super Downloads",
        ]
    )

    with tabs[0]:
        st.markdown("### Purpose")
        st.markdown(
            "- This mode trains fault-combination detectors for all non-empty subsets of 6 labels."
        )
        st.markdown("- Total combinations: 63 (`2^6 - 1`).")
        combo_count_df = pd.DataFrame(
            {"Combination Group Size": [1, 2, 3, 4, 5, 6], "Count": [6, 15, 20, 15, 6, 1]}
        )
        st.dataframe(combo_count_df, use_container_width=True, hide_index=True)
        st.info(
            "Storage is isolated from the main app. Super datasets and super artifacts do not mix with main pipeline."
        )

    with tabs[1]:
        st.markdown("### Register Super Dataset")
        upload = st.file_uploader(
            "Upload CSV or TXT",
            type=["csv", "txt"],
            key="super_upload_data",
        )
        txt_label_choice = None
        if upload is not None and Path(str(upload.name)).suffix.lower() == ".txt":
            txt_label_choice = st.selectbox(
                "Label to assign for TXT rows",
                ["none"] + SUPER_LABEL_SEQUENCE,
                index=0,
                key="super_txt_label_choice",
            )

        ds_name = st.text_input("Super dataset name", value="super_batch", key="super_ds_name")
        if upload is not None:
            try:
                parsed_df, src_name = parse_super_input(
                    upload,
                    label_for_txt=None if txt_label_choice in {None, "none"} else txt_label_choice,
                )
                parsed_df, _ = apply_optional_time_window_selector(
                    parsed_df,
                    key_prefix="super_data_registry_upload",
                    label_text="Select particular time window before register",
                )
                st.write("Preview", parsed_df.head())
                st.write(f"Shape: {parsed_df.shape[0]} rows x {parsed_df.shape[1]} columns")
                if st.button("Register Super Dataset", type="primary", key="super_register_dataset_btn"):
                    entry = register_super_dataset(user_id, ds_name, src_name, parsed_df)
                    write_activity_log(
                        user_id,
                        "super_training",
                        "register_dataset",
                        "Registered dataset in Super Training workspace.",
                        target_type="dataset",
                        target_name=str(entry.get("display_name", entry.get("name", ds_name))),
                        details={"dataset_id": entry.get("dataset_id"), "rows": entry.get("rows"), "columns": entry.get("columns")},
                    )
                    st.success(f"Registered: {super_dataset_label(entry)}")
                    st.rerun()
            except Exception as exc:
                st.error(f"Failed to parse/upload dataset: {exc}")

        st.markdown("#### Registered Super Datasets")
        super_datasets = list_super_datasets(user_id)
        if not super_datasets:
            st.info("No super datasets registered yet.")
        else:
            ds_table = pd.DataFrame(super_datasets)
            ds_show_cols = [c for c in ["dataset_id", "display_name", "rows", "columns", "registered_at", "file_path"] if c in ds_table.columns]
            st.dataframe(ds_table[ds_show_cols], use_container_width=True, hide_index=True)

    with tabs[2]:
        st.markdown("### Super R&D Snapshot")
        super_datasets = list_super_datasets(user_id)
        if not super_datasets:
            st.info("Register a super dataset first.")
        else:
            options = {super_dataset_label(d): d for d in super_datasets}
            selected_label = st.selectbox("Select dataset", list(options.keys()), key="super_rnd_dataset_select")
            selected_entry = options[selected_label]
            df = load_super_dataset(selected_entry["file_path"])
            if TARGET_COLUMN in df.columns:
                dist = df[TARGET_COLUMN].apply(map_label_name).value_counts().rename_axis("Label").reset_index(name="Rows")
                fig = px.bar(dist, x="Label", y="Rows", color="Label", title="Label Distribution (Super Dataset)")
                fig.update_layout(height=360, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning(f"Target column `{TARGET_COLUMN}` not found.")
            numeric = df.select_dtypes(include=[np.number]).copy()
            if not numeric.empty:
                corr = numeric.corr().fillna(0)
                heat = px.imshow(corr, color_continuous_scale="YlGnBu", title="Numeric Correlation Heatmap")
                heat.update_layout(height=460)
                st.plotly_chart(heat, use_container_width=True)
            if len(super_datasets) >= 2 and TARGET_COLUMN in df.columns:
                st.markdown("#### Old vs New Label Mix")
                sorted_ds = sorted(super_datasets, key=lambda d: str(d.get("registered_at", "")), reverse=True)
                new_entry = sorted_ds[0]
                old_entry = sorted_ds[1]
                try:
                    old_df = load_super_dataset(old_entry["file_path"])
                    new_df = load_super_dataset(new_entry["file_path"])
                    if TARGET_COLUMN in old_df.columns and TARGET_COLUMN in new_df.columns:
                        old_dist = old_df[TARGET_COLUMN].apply(map_label_name).value_counts(normalize=True)
                        new_dist = new_df[TARGET_COLUMN].apply(map_label_name).value_counts(normalize=True)
                        all_labels = sorted(set(old_dist.index.tolist()) | set(new_dist.index.tolist()))
                        cmp_rows: list[dict[str, float | str]] = []
                        for lbl in all_labels:
                            ov = float(old_dist.get(lbl, 0.0))
                            nv = float(new_dist.get(lbl, 0.0))
                            cmp_rows.append(
                                {
                                    "label": lbl,
                                    "old_pct": ov * 100.0,
                                    "new_pct": nv * 100.0,
                                    "delta_pct": (nv - ov) * 100.0,
                                }
                            )
                        cmp_df = pd.DataFrame(cmp_rows)
                        st.caption(
                            f"Latest: {new_entry.get('display_name', new_entry.get('name', 'new'))} | "
                            f"Previous: {old_entry.get('display_name', old_entry.get('name', 'old'))}"
                        )
                        st.dataframe(cmp_df, use_container_width=True, hide_index=True)
                        cmp_fig = px.bar(
                            cmp_df,
                            x="label",
                            y=["old_pct", "new_pct"],
                            barmode="group",
                            title="Old vs New Label Percentage",
                        )
                        cmp_fig.update_layout(height=340)
                        st.plotly_chart(cmp_fig, use_container_width=True)
                except Exception as exc:
                    st.warning(f"Could not render old-vs-new comparison: {exc}")
            st.dataframe(df.head(200), use_container_width=True)

    with tabs[3]:
        st.markdown("### Train Combination Models")
        super_datasets = list_super_datasets(user_id)
        if not super_datasets:
            st.info("Register a super dataset first.")
        else:
            options = {super_dataset_label(d): d for d in super_datasets}
            selected_label = st.selectbox("Select training dataset", list(options.keys()), key="super_train_dataset_select")
            selected_entry = options[selected_label]
            train_df = load_super_dataset(selected_entry["file_path"])
            if TARGET_COLUMN not in train_df.columns:
                st.error(f"Selected dataset must include `{TARGET_COLUMN}`.")
            else:
                algos = st.multiselect(
                    "Train algorithms",
                    ["xgboost", "tensorflow_dense"],
                    default=["xgboost", "tensorflow_dense"],
                    format_func=pretty_model_name,
                    key="super_train_algos",
                )
                test_ratio = st.slider("Test ratio", 0.1, 0.4, 0.2, 0.05, key="super_train_test_ratio")
                tf_epochs = st.slider("TensorFlow epochs", 10, 300, 60, 10, key="super_train_tf_epochs")
                tf_batch = st.selectbox("TensorFlow batch size", [32, 64, 128, 256], index=1, key="super_train_tf_batch")
                st.caption("Compute size = 63 combinations x selected algorithms")

                if st.button("Start Super Training", type="primary", key="super_train_start_btn"):
                    if not algos:
                        st.error("Select at least one algorithm.")
                    else:
                        progress = st.progress(0.0)
                        status = st.empty()
                        started = datetime.now()
                        write_activity_log(
                            user_id,
                            "super_training",
                            "start_training",
                            "Started 63-combination training run.",
                            target_type="dataset",
                            target_name=str(selected_entry.get("display_name", selected_entry.get("name", "super_dataset"))),
                            details={"algorithms": algos, "test_ratio": float(test_ratio), "tf_epochs": int(tf_epochs), "tf_batch": int(tf_batch)},
                        )

                        def on_super_progress(cur: int, total: int, msg: str) -> None:
                            total = max(total, 1)
                            progress.progress(min(cur / total, 1.0))
                            elapsed = (datetime.now() - started).total_seconds()
                            eta = (elapsed / cur) * (total - cur) if cur > 0 else 0.0
                            status.info(f"{msg} | {cur}/{total} | Elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

                        try:
                            board = train_super_combo_models(
                                user_id=user_id,
                                dataset_entry=selected_entry,
                                train_df=train_df,
                                selected_algorithms=algos,
                                test_size=float(test_ratio),
                                tf_epochs=int(tf_epochs),
                                tf_batch_size=int(tf_batch),
                                progress_callback=on_super_progress,
                            )
                            progress.progress(1.0)
                            elapsed = (datetime.now() - started).total_seconds()
                            status.success(f"Super training completed in {elapsed:.0f}s.")
                            st.session_state["super_train_leaderboard"] = board
                            write_activity_log(
                                user_id,
                                "super_training",
                                "complete_training",
                                "Completed 63-combination training run.",
                                target_type="dataset",
                                target_name=str(selected_entry.get("display_name", selected_entry.get("name", "super_dataset"))),
                                details={"trained_rows": int(len(board)), "elapsed_seconds": round(elapsed, 2)},
                            )
                        except Exception as exc:
                            st.error(f"Super training failed: {exc}")
                            write_activity_log(
                                user_id,
                                "super_training",
                                "complete_training",
                                "Super training failed.",
                                status="error",
                                target_type="dataset",
                                target_name=str(selected_entry.get("display_name", selected_entry.get("name", "super_dataset"))),
                                details={"error": str(exc)},
                            )

                board = st.session_state.get("super_train_leaderboard")
                if isinstance(board, pd.DataFrame) and not board.empty:
                    show_cols = [
                        c
                        for c in [
                            "model_id",
                            "algorithm",
                            "combo_size",
                            "combo_labels",
                            "accuracy",
                            "precision",
                            "recall",
                            "f1_macro",
                            "train_f1_macro",
                            "generalization_gap",
                            "fit_health",
                            "fit_seconds",
                        ]
                        if c in board.columns
                    ]
                    st.markdown("#### Current Super Training Results")
                    st.dataframe(board[show_cols], use_container_width=True, hide_index=True)
                    top_board = board.head(20).copy()
                    top_board["algorithm_pretty"] = top_board["algorithm"].apply(pretty_model_name)
                    fig = px.bar(
                        top_board,
                        x="model_id",
                        y="accuracy",
                        color="algorithm_pretty",
                        title="Top 20 Super Models by Accuracy",
                    )
                    fig.update_layout(height=430)
                    st.plotly_chart(fig, use_container_width=True)

    with tabs[4]:
        st.markdown("### Super Model Registry")
        reg_df = build_super_registry(user_id)
        if reg_df.empty:
            st.info("No super models available yet.")
        else:
            reg_df = reg_df.copy()
            reg_df["algorithm_pretty"] = reg_df["model_name"].apply(pretty_model_name)
            f1, f2, f3, f4 = st.columns([1.1, 1.2, 1.0, 1.0])
            algo_filter = f1.selectbox(
                "Algorithm",
                ["all", "xgboost", "tensorflow_dense"],
                index=0,
                key="super_registry_algo_filter",
                format_func=lambda x: "All" if x == "all" else pretty_model_name(x),
            )
            ds_opts = ["all"] + sorted(reg_df["dataset_name"].dropna().astype(str).unique().tolist())
            ds_filter = f2.selectbox("Dataset", ds_opts, index=0, key="super_registry_dataset_filter")
            size_filter = f3.selectbox(
                "Combo size",
                ["all"] + [str(i) for i in range(1, 7)],
                index=0,
                key="super_registry_size_filter",
            )
            sort_by = f4.selectbox("Sort", ["latest", "accuracy", "f1_macro"], index=0, key="super_registry_sort")

            filtered = reg_df.copy()
            if algo_filter != "all":
                filtered = filtered[filtered["model_name"] == algo_filter]
            if ds_filter != "all":
                filtered = filtered[filtered["dataset_name"] == ds_filter]
            if size_filter != "all":
                filtered = filtered[filtered["combo_size"] == int(size_filter)]
            sort_col = {"latest": "created_at_dt", "accuracy": "accuracy", "f1_macro": "f1_macro"}[sort_by]
            filtered = filtered.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)
            st.caption(f"Models in registry: {len(reg_df)} | After filters: {len(filtered)}")
            st.dataframe(
                filtered[
                    [
                        "model_id",
                        "algorithm_pretty",
                        "combo_size",
                        "combo_labels",
                        "dataset_name",
                        "accuracy",
                        "f1_macro",
                        "fit_health",
                        "created_at",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
            if filtered.empty:
                st.info("No model available for selected filters.")
            else:
                options = {
                    (
                        f"{r['model_id']} | {pretty_model_name(str(r['model_name']))} "
                        f"| size={int(r['combo_size'])} | acc={float(r['accuracy']):.2f}"
                    ): r["artifact_path"]
                    for _, r in filtered.iterrows()
                }
                selected = st.selectbox("Select super model", list(options.keys()), key="super_registry_model_select")
                selected_path = options[selected]
                p = Path(selected_path)
                st.download_button(
                    "Download Selected Super Model",
                    data=p.read_bytes(),
                    file_name=p.name,
                    mime="application/octet-stream",
                    key=f"super_registry_download_{p.stem}",
                )
                confirm_delete = st.checkbox("Confirm delete selected super model", value=False, key="super_registry_delete_confirm")
                if st.button("Delete Selected Super Model", key="super_registry_delete_btn", disabled=not confirm_delete):
                    try:
                        delete_super_artifact(selected_path)
                        write_activity_log(
                            user_id,
                            "super_training",
                            "delete_model",
                            "Deleted super model artifact.",
                            target_type="model",
                            target_name=p.name,
                        )
                        st.success("Deleted selected super model.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")

    with tabs[5]:
        st.markdown("### Super Operational Compare")
        st.caption("Auto best-fit flow: evaluate all filtered super models, rank top XGBoost/TensorFlow, then open detailed dashboard on selected best model.")
        reg_df = build_super_registry(user_id)
        if reg_df.empty:
            st.info("No super models available. Train models first.")
        else:
            reg_df = reg_df.copy().sort_values(by="created_at_dt", ascending=False, na_position="last").reset_index(drop=True)
            reg_df["algorithm_pretty"] = reg_df["model_name"].apply(pretty_model_name)
            reg_df["combo_key_short"] = reg_df["combo_labels"].astype(str).str.replace(", ", "+", regex=False)
            reg_df["combo_key_short"] = reg_df["combo_key_short"].apply(lambda s: s if len(s) <= 34 else s[:34] + "...")
            reg_df["super_short_id"] = [f"SM-{i + 1:03d}" for i in range(len(reg_df))]

            st.markdown("#### Super Model Manager")
            fc1, fc2, fc3, fc4 = st.columns([1.2, 1.2, 1.0, 1.0])
            algo_filter = fc1.selectbox(
                "Algorithm",
                ["all", "xgboost", "tensorflow_dense"],
                index=0,
                key="super_ops_algo_filter",
                format_func=lambda x: "All" if x == "all" else pretty_model_name(x),
            )
            ds_opts = ["all"] + sorted(reg_df["dataset_name"].dropna().astype(str).unique().tolist())
            ds_filter = fc2.selectbox("Dataset", ds_opts, index=0, key="super_ops_ds_filter")
            combo_filter = fc3.multiselect("Group size", [1, 2, 3, 4, 5, 6], default=[1, 2, 3, 4, 5, 6], key="super_ops_combo_filter")
            sort_by = fc4.selectbox("Sort by", ["latest", "accuracy", "f1_macro"], index=0, key="super_ops_sort")

            filtered_reg = reg_df.copy()
            if algo_filter != "all":
                filtered_reg = filtered_reg[filtered_reg["model_name"] == algo_filter]
            if ds_filter != "all":
                filtered_reg = filtered_reg[filtered_reg["dataset_name"] == ds_filter]
            if combo_filter:
                filtered_reg = filtered_reg[filtered_reg["combo_size"].isin(combo_filter)]
            sort_col = {"latest": "created_at_dt", "accuracy": "accuracy", "f1_macro": "f1_macro"}[sort_by]
            filtered_reg = filtered_reg.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)

            st.caption(f"Total super models: {len(reg_df)} | After filters: {len(filtered_reg)}")
            if filtered_reg.empty:
                st.warning("No models match current filters.")
            else:
                st.dataframe(
                    filtered_reg[
                        [
                            "super_short_id",
                            "algorithm_pretty",
                            "combo_size",
                            "combo_key_short",
                            "dataset_name",
                            "accuracy",
                            "f1_macro",
                            "created_at",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                with st.expander("Show full model IDs (for audit)", expanded=False):
                    st.dataframe(
                        filtered_reg[
                            ["super_short_id", "model_id", "artifact_path", "combo_labels", "dataset_name"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

            st.markdown("#### Input Data")
            source_mode = st.radio(
                "Input source",
                ["Upload CSV/TXT", "Use registered super dataset"],
                horizontal=True,
                key="super_ops_source_mode",
            )
            input_df = None
            input_name = "input"
            if source_mode == "Upload CSV/TXT":
                upload = st.file_uploader("Upload input file", type=["csv", "txt"], key="super_ops_upload")
                txt_label_choice = None
                if upload is not None and Path(str(upload.name)).suffix.lower() == ".txt":
                    txt_label_choice = st.selectbox(
                        "Label to assign for TXT rows (optional)",
                        ["none"] + SUPER_LABEL_SEQUENCE,
                        index=0,
                        key="super_ops_txt_label",
                    )
                if upload is not None:
                    try:
                        input_df, input_name = parse_super_input(
                            upload,
                            label_for_txt=None if txt_label_choice in {None, "none"} else txt_label_choice,
                        )
                    except Exception as exc:
                        st.error(f"Failed to parse input: {exc}")
            else:
                ds_rows = list_super_datasets(user_id)
                if ds_rows:
                    options = {super_dataset_label(d): d for d in ds_rows}
                    selected = st.selectbox("Select super dataset", list(options.keys()), key="super_ops_ds_select")
                    selected_entry = options[selected]
                    input_df = load_super_dataset(selected_entry["file_path"])
                    input_name = str(selected_entry.get("display_name", selected_entry.get("name", "dataset")))
                else:
                    st.info("No registered super datasets available.")

            if input_df is not None:
                input_df, _ = apply_optional_time_window_selector(
                    input_df,
                    key_prefix="super_ops_input",
                    label_text="Select particular time window for this input",
                )
                st.write(f"Input: `{input_name}` | shape: {input_df.shape[0]} x {input_df.shape[1]}")

            st.caption("Mode: Auto best-fit routing (all filtered models are evaluated in backend).")
            view_mode = "Batch Compare"

            if view_mode == "Active Model Dashboard":
                if filtered_reg.empty:
                    st.info("No model available for Active Mode.")
                else:
                    active_options = {
                        (
                            f"{r['super_short_id']} | {r['algorithm_pretty']} | "
                            f"size={int(r['combo_size'])} | {r['combo_key_short']}"
                        ): str(r["artifact_path"])
                        for _, r in filtered_reg.iterrows()
                    }
                    active_label = st.selectbox("Active super model", list(active_options.keys()), key="super_ops_active_model")
                    active_path = active_options[active_label]
                    if input_df is not None and st.button("Run Active Super Model", type="primary", key="super_ops_active_run_btn"):
                        try:
                            artifact = load_super_artifact(active_path)
                            validation = validate_inference_dataframe(input_df, artifact.get("feature_columns", []))
                            if not validation.is_valid:
                                for err in validation.errors:
                                    st.error(err)
                            else:
                                out_df, has_time = run_dashboard_inference(artifact, input_df, progress_callback=None)
                                st.session_state["super_ops_active_result"] = {
                                    "artifact_path": active_path,
                                    "df": out_df,
                                    "has_time": has_time,
                                    "input_name": input_name,
                                }
                        except Exception as exc:
                            st.error(f"Active model run failed: {exc}")

                    active_payload = st.session_state.get("super_ops_active_result")
                    if (
                        isinstance(active_payload, dict)
                        and str(active_payload.get("artifact_path", "")) == str(active_path)
                    ):
                        artifact = load_super_artifact(active_path)
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Model", pretty_model_name(str(artifact.get("model_name", "model"))))
                        c2.metric("Combination Size", f"{int(artifact.get('combo_size', 0))}")
                        c3.metric("Combination", ", ".join(artifact.get("combo_labels", [])))
                        render_prediction_diagnostics_panel(
                            active_payload["df"],
                            bool(active_payload.get("has_time", False)),
                            artifact,
                            key_prefix="super_ops_active_panel",
                            title="Active Super Model Diagnostics",
                            include_download=True,
                        )

            else:
                if filtered_reg.empty:
                    st.info("No model available for Batch Compare.")
                elif input_df is not None and st.button("Run Batch Super Comparison", type="primary", key="super_ops_run_btn"):
                    paths = filtered_reg["artifact_path"].astype(str).tolist()
                    total = max(len(paths), 1)
                    progress = st.progress(0.0)
                    status = st.empty()
                    started = datetime.now()
                    rows: list[dict] = []
                    outputs: dict[str, dict] = {}
                    for i, p in enumerate(paths, start=1):
                        row = filtered_reg[filtered_reg["artifact_path"] == p].iloc[0]
                        try:
                            artifact = load_super_artifact(p)
                            validation = validate_inference_dataframe(input_df, artifact.get("feature_columns", []))
                            if not validation.is_valid:
                                rows.append(
                                    {
                                        "super_short_id": row["super_short_id"],
                                        "model_id": row["model_id"],
                                        "algorithm_pretty": row["algorithm_pretty"],
                                        "combo_size": int(row["combo_size"]),
                                        "combo_labels": row["combo_labels"],
                                        "score_basis": "validation_error",
                                        "accuracy": np.nan,
                                        "f1": np.nan,
                                        "avg_confidence": np.nan,
                                        "match_ratio": np.nan,
                                        "training_accuracy": float(pd.to_numeric(row.get("accuracy", np.nan), errors="coerce")),
                                        "fit_score": 0.0,
                                        "status": "validation_error",
                                    }
                                )
                            else:
                                out_df, has_time = run_dashboard_inference(artifact, input_df, progress_callback=None)
                                pred = out_df.get("predicted_label", pd.Series(dtype=object)).astype(str)
                                pos_label = str(artifact.get("positive_class_label", "in_combo"))
                                pred_bin = (pred == pos_label).astype(int).to_numpy()
                                avg_conf = pd.to_numeric(out_df.get("confidence", np.nan), errors="coerce")
                                avg_conf_v = float(avg_conf.mean()) if avg_conf.notna().any() else 0.5
                                match_ratio = float(np.mean(pred_bin)) if len(pred_bin) else 0.0
                                train_acc = float(pd.to_numeric(row.get("accuracy", np.nan), errors="coerce"))
                                if np.isnan(train_acc):
                                    train_acc = float(pd.to_numeric(artifact.get("metrics", {}).get("accuracy", np.nan), errors="coerce"))
                                if np.isnan(train_acc):
                                    train_acc = 0.5

                                if TARGET_COLUMN in out_df.columns:
                                    combo_set = set(artifact.get("combo_labels", []))
                                    y_true = out_df[TARGET_COLUMN].apply(map_label_name).isin(combo_set).astype(int).to_numpy()
                                    acc = float(accuracy_score(y_true, pred_bin))
                                    f1v = float(f1_score(y_true, pred_bin, zero_division=0))
                                    fit_score = (0.75 * acc) + (0.15 * f1v) + (0.10 * avg_conf_v)
                                    score_basis = "true_accuracy"
                                else:
                                    match_strength = match_ratio * avg_conf_v
                                    acc = (0.55 * match_strength) + (0.30 * train_acc) + (0.15 * avg_conf_v)
                                    f1v = np.nan
                                    fit_score = acc
                                    score_basis = "estimated_fit"

                                rows.append(
                                    {
                                        "super_short_id": row["super_short_id"],
                                        "model_id": row["model_id"],
                                        "algorithm_pretty": row["algorithm_pretty"],
                                        "combo_size": int(row["combo_size"]),
                                        "combo_labels": row["combo_labels"],
                                        "score_basis": score_basis,
                                        "accuracy": float(acc),
                                        "f1": float(f1v) if pd.notna(f1v) else np.nan,
                                        "avg_confidence": float(avg_conf_v),
                                        "match_ratio": float(match_ratio),
                                        "training_accuracy": float(train_acc),
                                        "fit_score": float(fit_score),
                                        "status": "ok",
                                    }
                                )
                                outputs[str(row["model_id"])] = {
                                    "artifact_path": p,
                                    "artifact": artifact,
                                    "df": out_df,
                                    "has_time": has_time,
                                }
                        except Exception:
                            rows.append(
                                {
                                    "super_short_id": row["super_short_id"],
                                    "model_id": row["model_id"],
                                    "algorithm_pretty": row["algorithm_pretty"],
                                    "combo_size": int(row["combo_size"]),
                                    "combo_labels": row["combo_labels"],
                                    "score_basis": "error",
                                    "accuracy": np.nan,
                                    "f1": np.nan,
                                    "avg_confidence": np.nan,
                                    "match_ratio": np.nan,
                                    "training_accuracy": np.nan,
                                    "fit_score": 0.0,
                                    "status": "error",
                                }
                            )
                        progress.progress(i / total)
                        elapsed = (datetime.now() - started).total_seconds()
                        eta = (elapsed / i) * (total - i) if i > 0 else 0.0
                        status.info(f"Batch compare {i}/{total} | Elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

                    result = pd.DataFrame(rows).sort_values(by="fit_score", ascending=False, na_position="last").reset_index(drop=True)
                    progress.progress(1.0)
                    status.success("Super batch comparison completed.")
                    st.session_state["super_ops_result"] = result
                    st.session_state["super_ops_outputs"] = outputs
                    st.session_state["super_ops_input_name"] = input_name
                    st.session_state["super_ops_run_token"] = datetime.now().strftime("%Y%m%d_%H%M%S")

                result = st.session_state.get("super_ops_result")
                outputs_map = st.session_state.get("super_ops_outputs", {})
                if isinstance(result, pd.DataFrame) and not result.empty:
                    valid_res = result[result["status"] == "ok"].copy()
                    if valid_res.empty:
                        st.warning("No valid model output for current input.")
                    else:
                        best = valid_res.iloc[0]
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Best Model", str(best["super_short_id"]), f"score {float(best['fit_score']):.2f}")
                        c2.metric("Best Algorithm", str(best["algorithm_pretty"]))
                        c3.metric("Best Group Size", f"{int(best['combo_size'])}")
                        c4.metric("Accuracy", f"{float(best['accuracy']):.2f}")
                        st.caption(
                            "If Label column exists: accuracy is true. If Label is missing: accuracy is estimated using confidence, match ratio, and training quality."
                        )

                        st.markdown("#### Top 5 Overall")
                        st.dataframe(
                            valid_res.head(5)[
                                [
                                    "super_short_id",
                                    "algorithm_pretty",
                                    "combo_size",
                                    "combo_labels",
                                    "score_basis",
                                    "accuracy",
                                    "avg_confidence",
                                    "match_ratio",
                                    "fit_score",
                                ]
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )

                        xgb_top = valid_res[valid_res["algorithm_pretty"] == pretty_model_name("xgboost")].head(5)
                        tf_top = valid_res[valid_res["algorithm_pretty"] == pretty_model_name("tensorflow_dense")].head(5)
                        tc1, tc2 = st.columns(2)
                        with tc1:
                            st.markdown("##### Top 5 XGBoost")
                            st.dataframe(
                                xgb_top[["super_short_id", "combo_size", "combo_labels", "accuracy", "fit_score"]] if not xgb_top.empty else pd.DataFrame(columns=["No rows"]),
                                use_container_width=True,
                                hide_index=True,
                            )
                        with tc2:
                            st.markdown("##### Top 5 TensorFlow")
                            st.dataframe(
                                tf_top[["super_short_id", "combo_size", "combo_labels", "accuracy", "fit_score"]] if not tf_top.empty else pd.DataFrame(columns=["No rows"]),
                                use_container_width=True,
                                hide_index=True,
                            )

                        st.markdown("#### Super Operational Dashboard (Auto-Routed Best)")
                        inspect_options = {
                            (
                                f"{r['super_short_id']} | {r['algorithm_pretty']} | C{int(r['combo_size'])} | "
                                f"acc={float(r['accuracy']):.2f} | score={float(r['fit_score']):.2f}"
                            ): str(r["model_id"])
                            for _, r in valid_res.head(5).iterrows()
                        }
                        selected_inspect = st.selectbox(
                            "Inspect one ranked model in dashboard",
                            list(inspect_options.keys()),
                            index=0,
                            key="super_ops_best_dash_select",
                        )
                        selected_model_id = inspect_options[selected_inspect]
                        payload = outputs_map.get(selected_model_id)
                        if isinstance(payload, dict):
                            out_df = payload.get("df")
                            artifact = payload.get("artifact")
                            has_time = bool(payload.get("has_time", False))
                            if isinstance(out_df, pd.DataFrame) and isinstance(artifact, dict):
                                render_prediction_diagnostics_panel(
                                    out_df,
                                    has_time,
                                    artifact,
                                    key_prefix="super_ops_best_dashboard_panel",
                                    title="Best-Fit Super Model Operational Dashboard",
                                    include_download=True,
                                )
                                st.markdown("#### Fault Diagnostics (Detailed)")
                                selected_row_df = valid_res[valid_res["model_id"] == selected_model_id]
                                if not selected_row_df.empty:
                                    selected_row = selected_row_df.iloc[0]
                                    c1, c2, c3 = st.columns(3)
                                    c1.metric("Selected Combo", str(selected_row["combo_labels"]))
                                    c2.metric("Selected Combo Size", f"{int(selected_row['combo_size'])}")
                                    c3.metric("Selected Model Accuracy", f"{float(selected_row['accuracy']):.2f}")

                                pos_label = str(artifact.get("positive_class_label", "in_combo"))
                                pred_series = out_df.get("predicted_label", pd.Series(dtype=object)).astype(str)
                                selected_match_ratio = float((pred_series == pos_label).mean()) if len(pred_series) else 0.0
                                st.caption(
                                    f"Selected model detected its combo pattern in **{selected_match_ratio:.2%}** of rows."
                                )

                                if not selected_row_df.empty:
                                    selected_combo_labels = [
                                        x.strip()
                                        for x in str(selected_row_df.iloc[0]["combo_labels"]).split(",")
                                        if x.strip()
                                    ]
                                else:
                                    selected_combo_labels = [str(x).strip() for x in artifact.get("combo_labels", []) if str(x).strip()]

                                combo_profile_rows: list[dict[str, float | str]] = []
                                if selected_combo_labels:
                                    if TARGET_COLUMN in out_df.columns:
                                        lbl_ser = out_df[TARGET_COLUMN].apply(map_label_name)
                                        combo_only = lbl_ser[lbl_ser.isin(selected_combo_labels)]
                                        if not combo_only.empty:
                                            counts = combo_only.value_counts(normalize=True)
                                            for lbl in selected_combo_labels:
                                                combo_profile_rows.append(
                                                    {
                                                        "fault": lbl,
                                                        "percent": float(counts.get(lbl, 0.0) * 100.0),
                                                    }
                                                )
                                        else:
                                            eq = 100.0 / max(len(selected_combo_labels), 1)
                                            for lbl in selected_combo_labels:
                                                combo_profile_rows.append({"fault": lbl, "percent": float(eq)})
                                    else:
                                        eq = 100.0 / max(len(selected_combo_labels), 1)
                                        for lbl in selected_combo_labels:
                                            combo_profile_rows.append({"fault": lbl, "percent": float(eq)})

                                if combo_profile_rows:
                                    combo_df = pd.DataFrame(combo_profile_rows).sort_values(by="percent", ascending=False)
                                    st.markdown("#### Selected Combo Fault Split (%)")
                                    p1, p2 = st.columns(2)
                                    with p1:
                                        sel_pie = px.pie(
                                            combo_df,
                                            names="fault",
                                            values="percent",
                                            title="Selected Model Fault Split (%)",
                                        )
                                        sel_pie.update_traces(textposition="inside", textinfo="percent+label")
                                        sel_pie.update_layout(height=360)
                                        st.plotly_chart(sel_pie, use_container_width=True)
                                    with p2:
                                        sel_bar = px.bar(
                                            combo_df,
                                            x="fault",
                                            y="percent",
                                            color="fault",
                                            title="Selected Fault Percentage",
                                        )
                                        sel_bar.update_layout(height=360, showlegend=False)
                                        st.plotly_chart(sel_bar, use_container_width=True)

                                    st.dataframe(
                                        combo_df.rename(columns={"percent": "fault_percent"}),
                                        use_container_width=True,
                                        hide_index=True,
                                    )
                                    if TARGET_COLUMN not in out_df.columns:
                                        st.caption(
                                            "Input has no Label column. Split is shown within selected combo model context."
                                        )

                                if TARGET_COLUMN in out_df.columns:
                                    with st.expander("Optional: Full Input Fault Distribution (all labels)", expanded=False):
                                        actual_df = (
                                            out_df[TARGET_COLUMN]
                                            .apply(map_label_name)
                                            .value_counts(normalize=True)
                                            .rename_axis("fault")
                                            .reset_index(name="percent")
                                        )
                                        actual_df["percent"] = actual_df["percent"] * 100.0
                                        act_c1, act_c2 = st.columns(2)
                                        with act_c1:
                                            act_pie = px.pie(actual_df, names="fault", values="percent", title="Actual Fault Mix (%)")
                                            act_pie.update_traces(textposition="inside", textinfo="percent+label")
                                            act_pie.update_layout(height=340)
                                            st.plotly_chart(act_pie, use_container_width=True)
                                        with act_c2:
                                            act_bar = px.bar(actual_df, x="fault", y="percent", color="fault", title="Actual Fault Percentage")
                                            act_bar.update_layout(height=340, showlegend=False)
                                            st.plotly_chart(act_bar, use_container_width=True)

                        st.download_button(
                            "Download Super Compare Report (CSV)",
                            data=valid_res.to_csv(index=False).encode("utf-8"),
                            file_name=f"super_compare_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            key="super_ops_download_report_csv",
                        )

    with tabs[6]:
        st.markdown("### Super Inference")
        st.caption("Select any super model and run unseen data checks with detailed diagnostics.")
        reg_df = build_super_registry(user_id)
        if reg_df.empty:
            st.info("No super models available. Train models first.")
        else:
            reg_df = reg_df.copy()
            reg_df["algorithm_pretty"] = reg_df["model_name"].apply(pretty_model_name)
            c1, c2, c3 = st.columns([1.2, 1.1, 1.1])
            algo_filter = c1.selectbox(
                "Algorithm",
                ["all", "xgboost", "tensorflow_dense"],
                index=0,
                key="super_inf_algo_filter",
                format_func=lambda x: "All" if x == "all" else pretty_model_name(x),
            )
            size_filter = c2.selectbox("Combo size", ["all"] + [str(i) for i in range(1, 7)], index=0, key="super_inf_size_filter")
            sort_by = c3.selectbox("Sort", ["latest", "accuracy", "f1_macro"], index=0, key="super_inf_sort")

            inf_df = reg_df.copy()
            if algo_filter != "all":
                inf_df = inf_df[inf_df["model_name"] == algo_filter]
            if size_filter != "all":
                inf_df = inf_df[inf_df["combo_size"] == int(size_filter)]
            sort_col = {"latest": "created_at_dt", "accuracy": "accuracy", "f1_macro": "f1_macro"}[sort_by]
            inf_df = inf_df.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)

            if inf_df.empty:
                st.warning("No super models available for these filters.")
            else:
                model_options = {
                    (
                        f"{r['model_id']} | {r['algorithm_pretty']} | size={int(r['combo_size'])} "
                        f"| acc={float(r['accuracy']):.2f}"
                    ): str(r["artifact_path"])
                    for _, r in inf_df.iterrows()
                }
                selected_label = st.selectbox("Select super model", list(model_options.keys()), key="super_inf_model")
                selected_path = model_options[selected_label]
                artifact = load_super_artifact(selected_path)

                src_mode = st.radio(
                    "Input source",
                    ["Upload CSV/TXT", "Use registered super dataset"],
                    horizontal=True,
                    key="super_inf_source_mode",
                )
                input_df = None
                if src_mode == "Upload CSV/TXT":
                    up = st.file_uploader("Upload input", type=["csv", "txt"], key="super_inf_upload")
                    txt_label_choice = None
                    if up is not None and Path(str(up.name)).suffix.lower() == ".txt":
                        txt_label_choice = st.selectbox("TXT label (optional)", ["none"] + SUPER_LABEL_SEQUENCE, index=0, key="super_inf_txt_label")
                    if up is not None:
                        try:
                            input_df, _ = parse_super_input(
                                up,
                                label_for_txt=None if txt_label_choice in {None, "none"} else txt_label_choice,
                            )
                        except Exception as exc:
                            st.error(f"Parse failed: {exc}")
                else:
                    ds_rows = list_super_datasets(user_id)
                    if ds_rows:
                        ds_options = {super_dataset_label(d): d for d in ds_rows}
                        chosen_ds = st.selectbox("Select super dataset", list(ds_options.keys()), key="super_inf_ds_select")
                        input_df = load_super_dataset(ds_options[chosen_ds]["file_path"])
                    else:
                        st.info("No registered super dataset available.")

                if input_df is not None:
                    input_df, _ = apply_optional_time_window_selector(
                        input_df,
                        key_prefix="super_inference_input",
                        label_text="Select particular time window for inference input",
                    )

                if input_df is not None and st.button("Run Super Inference", type="primary", key="super_inf_run"):
                    validation = validate_inference_dataframe(input_df, artifact.get("feature_columns", []))
                    for err in validation.errors:
                        st.error(err)
                    for warn in validation.warnings:
                        st.warning(warn)
                    if validation.is_valid:
                        try:
                            out_df, has_time = run_dashboard_inference(artifact, input_df, progress_callback=None)
                            st.session_state["super_inf_result"] = {
                                "artifact_path": selected_path,
                                "df": out_df,
                                "has_time": has_time,
                            }
                        except Exception as exc:
                            st.error(f"Inference failed: {exc}")

                res = st.session_state.get("super_inf_result")
                if isinstance(res, dict) and str(res.get("artifact_path", "")) == str(selected_path):
                    out_df = res["df"]
                    has_time = bool(res.get("has_time", False))
                    if TARGET_COLUMN in out_df.columns:
                        combo_labels = set(artifact.get("combo_labels", []))
                        y_true = out_df[TARGET_COLUMN].apply(map_label_name).isin(combo_labels).astype(int)
                        y_pred = out_df["predicted_label"].astype(str).eq(str(artifact.get("positive_class_label", "in_combo"))).astype(int)
                        m1, m2 = st.columns(2)
                        m1.metric("Combo Accuracy", f"{accuracy_score(y_true, y_pred):.2f}")
                        m2.metric("Combo F1", f"{f1_score(y_true, y_pred, zero_division=0):.2f}")
                    render_prediction_diagnostics_panel(
                        out_df,
                        has_time,
                        artifact,
                        key_prefix="super_inference_panel",
                        title="Super Inference Diagnostics",
                        include_download=True,
                    )

    with tabs[7]:
        st.markdown("### Super Downloads")
        st.caption("Download all super models by category in zip bundles.")
        reg_df = build_super_registry(user_id)
        if reg_df.empty:
            st.info("No super models available.")
        else:
            reg_df = reg_df.copy()
            xgb_df = reg_df[reg_df["model_name"] == "xgboost"].copy()
            tf_df = reg_df[reg_df["model_name"] == "tensorflow_dense"].copy()
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Super Models", f"{len(reg_df)}")
            c2.metric("XGBoost", f"{len(xgb_df)}")
            c3.metric("TensorFlow", f"{len(tf_df)}")

            def build_zip(df_rows: pd.DataFrame) -> bytes:
                mem = io.BytesIO()
                with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for _, r in df_rows.iterrows():
                        p = Path(str(r["artifact_path"]))
                        if p.exists():
                            zf.writestr(f"models/{p.name}", p.read_bytes())
                    zf.writestr(
                        "manifest.csv",
                        df_rows[
                            ["model_id", "model_name", "combo_size", "combo_labels", "dataset_name", "accuracy", "f1_macro", "created_at", "artifact_path"]
                        ].to_csv(index=False),
                    )
                mem.seek(0)
                return mem.getvalue()

            if not xgb_df.empty:
                st.download_button(
                    "Download All XGBoost (ZIP)",
                    data=build_zip(xgb_df),
                    file_name=f"super_xgboost_models_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                    mime="application/zip",
                    key="super_download_xgb_zip",
                )
            if not tf_df.empty:
                st.download_button(
                    "Download All TensorFlow (ZIP)",
                    data=build_zip(tf_df),
                    file_name=f"super_tensorflow_models_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                    mime="application/zip",
                    key="super_download_tf_zip",
                )
            st.download_button(
                "Download Combined (ZIP)",
                data=build_zip(reg_df),
                file_name=f"super_all_models_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                mime="application/zip",
                key="super_download_all_zip",
            )


def show_import_model_page(user_id: str) -> None:
    st.subheader("Import Existing Model")
    st.caption("Import trusted model artifacts/bundles into this local software for inference and dashboard usage.")
    st.warning(
        "Security note: importing unknown `.pkl/.joblib` can execute code during load. "
        "Only import from trusted internal sources."
    )

    kind_col, mode_col = st.columns(2)
    import_kind = kind_col.selectbox(
        "Which model is this?",
        ["Auto Detect", "Supervised", "Neural Network", "TensorFlow", "Unsupervised"],
        index=0,
    )
    import_mode = mode_col.radio(
        "Import type",
        ["Full artifact (.pkl/.joblib)", "Bundle (.zip)"],
        horizontal=True,
    )

    with st.expander("Minimum and Maximum Files (Import Requirements)", expanded=True):
        if import_mode == "Full artifact (.pkl/.joblib)":
            st.markdown("**Minimum required:**")
            st.markdown("- 1 file: artifact dictionary (`.pkl` or `.joblib`) containing model + preprocessor + metadata")
            st.markdown("**Maximum/recommended:**")
            st.markdown("- Same 1 file is enough. No extra files required.")
        else:
            st.markdown("**Minimum required (supported):**")
            st.markdown("- ZIP must include `full_artifact.pkl`")
            st.markdown("**Maximum/recommended (typical export bundle):**")
            st.markdown("- `full_artifact.pkl`")
            st.markdown("- `metadata.json`")
            st.markdown("- `feature_columns.json`")
            st.markdown("- `preprocessor.pkl`")
            st.markdown("- `model.pkl` or `model.keras` / `model.h5`")
            st.markdown("- Optional: `label_encoder.pkl`, `unknown_detector.pkl`, `scaler.pkl`, `imputer.pkl`")

    dataset_override = st.text_input(
        "Dataset name to assign after import (optional)",
        value="",
        help="Leave blank to keep artifact dataset name.",
    )

    uploader_types = ["pkl", "joblib"] if import_mode == "Full artifact (.pkl/.joblib)" else ["zip"]
    uploaded = st.file_uploader(
        "Upload file to import",
        type=uploader_types,
        key="import_model_upload",
    )
    if uploaded is None:
        st.info("Upload a file to validate and import.")
        return

    payload, bundle_files, load_err = _load_uploaded_artifact_payload(uploaded, import_mode)
    if bundle_files:
        st.markdown("#### Bundle Contents")
        st.dataframe(pd.DataFrame({"file": bundle_files}), use_container_width=True, hide_index=True)
    if load_err:
        st.error(load_err)
        return

    candidate_artifact: dict | None = None
    raw_errors: list[str] = []
    raw_warnings: list[str] = []

    if isinstance(payload, dict):
        st.success("Detected full artifact dictionary.")
        candidate_artifact = payload.copy()
    else:
        model_obj = payload
        st.info(
            "Detected raw model object (not a full artifact dictionary). "
            "Please provide metadata below so the model can be imported."
        )
        st.caption(f"Detected object type: `{model_obj.__class__.__module__}.{model_obj.__class__.__name__}`")

        inferred_name = _guess_model_name_from_object(model_obj)
        model_name = st.text_input(
            "Model key name",
            value=inferred_name,
            help="Examples: xgboost, random_forest, tensorflow_dense, isolation_forest.",
            key="import_raw_model_name",
        )
        custom_display = st.text_input(
            "Display name (optional)",
            value=pretty_model_name(model_name) if model_name in MODEL_NAME_MAP else "",
            key="import_raw_custom_display",
        )

        if import_kind == "Unsupervised":
            artifact_type = "unsupervised"
        elif import_kind in {"Supervised", "Neural Network", "TensorFlow"}:
            artifact_type = "supervised"
        else:
            artifact_type = st.radio(
                "Model behavior type",
                ["supervised", "unsupervised"],
                horizontal=True,
                key="import_raw_type",
            )

        dataset_entries = list_datasets(user_id)
        dataset_by_label = {
            str(d.get("display_name", d.get("name", "dataset"))): d
            for d in dataset_entries
        }
        dataset_labels = ["none"] + sorted(dataset_by_label.keys())
        ref_dataset_label = st.selectbox(
            "Reference dataset for feature schema (recommended)",
            dataset_labels,
            index=1 if len(dataset_labels) > 1 else 0,
            key="import_raw_ref_dataset",
        )
        ref_entry = dataset_by_label.get(ref_dataset_label) if ref_dataset_label != "none" else None
        ref_df: pd.DataFrame | None = None
        if ref_entry is not None:
            try:
                ref_df = load_dataset(ref_entry["file_path"])
            except Exception as exc:
                raw_errors.append(f"Failed to load reference dataset: {exc}")

        expected_n_features = getattr(model_obj, "n_features_in_", None)
        if expected_n_features is not None:
            st.caption(f"Model reports `n_features_in_ = {int(expected_n_features)}`")

        auto_features: list[str] = []
        if hasattr(model_obj, "feature_names_in_"):
            try:
                auto_features = [str(x) for x in list(model_obj.feature_names_in_)]
            except Exception:
                auto_features = []
        if not auto_features and ref_df is not None:
            auto_features = [
                c
                for c in ref_df.columns
                if c != TARGET_COLUMN and not any(k in str(c).lower() for k in ["time", "date", "timestamp"])
            ]
        if not auto_features and expected_n_features is not None:
            auto_features = [f"f{i+1}" for i in range(int(expected_n_features))]

        feature_text_default = ", ".join(auto_features)
        feature_text = st.text_area(
            "Feature columns (comma-separated, order must match model training order)",
            value=feature_text_default,
            height=120,
            key="import_raw_features",
        )
        feature_columns = [c.strip() for c in feature_text.split(",") if c.strip()]
        feature_columns = list(dict.fromkeys(feature_columns))
        st.caption(f"Configured features: {len(feature_columns)}")

        if expected_n_features is not None and feature_columns and len(feature_columns) != int(expected_n_features):
            raw_warnings.append(
                f"Feature count mismatch: model expects {int(expected_n_features)}, configured {len(feature_columns)}."
            )

        preproc_mode = st.radio(
            "Preprocessor setup",
            [
                "Identity (no preprocessing)",
                "Fit standard imputer+scaler from reference dataset",
                "Upload preprocessor (.pkl/.joblib)",
            ],
            key="import_raw_preproc_mode",
        )

        preprocessor_obj: object | None = None
        if preproc_mode == "Identity (no preprocessing)":
            preprocessor_obj = IdentityPreprocessor()
        elif preproc_mode == "Fit standard imputer+scaler from reference dataset":
            if ref_df is None:
                raw_errors.append("Reference dataset is required to fit preprocessor.")
            elif not feature_columns:
                raw_errors.append("Feature columns are required to fit preprocessor.")
            else:
                missing = [c for c in feature_columns if c not in ref_df.columns]
                if missing:
                    raw_errors.append(
                        "These configured features are missing in reference dataset: "
                        + ", ".join(missing[:20])
                        + (" ..." if len(missing) > 20 else "")
                    )
                else:
                    try:
                        preprocessor_obj = _build_numeric_preprocessor(feature_columns, ref_df)
                    except Exception as exc:
                        raw_errors.append(f"Failed to fit preprocessor: {exc}")
        else:
            preproc_upload = st.file_uploader(
                "Upload preprocessor file",
                type=["pkl", "joblib"],
                key="import_raw_preprocessor_upload",
            )
            if preproc_upload is None:
                raw_errors.append("Upload preprocessor file is required for selected preprocessor mode.")
            else:
                try:
                    preprocessor_obj = joblib.load(io.BytesIO(preproc_upload.getvalue()))
                except Exception as exc:
                    raw_errors.append(f"Failed to load preprocessor file: {exc}")

        label_encoder_obj = None
        normal_label_value = None
        if artifact_type == "supervised":
            encoder_mode = st.radio(
                "Label encoder setup",
                ["Build encoder from class labels", "Upload label encoder (.pkl/.joblib)"],
                key="import_raw_encoder_mode",
            )
            if encoder_mode == "Build encoder from class labels":
                class_text = st.text_input(
                    "Class labels by model output index (comma-separated)",
                    value="0,1,2,3,4,5",
                    key="import_raw_class_labels",
                )
                class_labels = [x.strip() for x in class_text.split(",") if x.strip()]
                if not class_labels:
                    raw_errors.append("At least one class label is required.")
                elif len(set(class_labels)) != len(class_labels):
                    raw_errors.append("Class labels must be unique.")
                else:
                    le = LabelEncoder()
                    le.classes_ = np.array(class_labels, dtype=object)
                    label_encoder_obj = le
            else:
                encoder_upload = st.file_uploader(
                    "Upload label encoder file",
                    type=["pkl", "joblib"],
                    key="import_raw_label_encoder_upload",
                )
                if encoder_upload is None:
                    raw_errors.append("Upload label encoder file is required for selected encoder mode.")
                else:
                    try:
                        label_encoder_obj = joblib.load(io.BytesIO(encoder_upload.getvalue()))
                    except Exception as exc:
                        raw_errors.append(f"Failed to load label encoder: {exc}")
        else:
            normal_label_value = st.selectbox(
                "Normal label (used by unsupervised inference output)",
                list(DEFAULT_LABEL_MAP.values()),
                index=0,
                key="import_raw_normal_label",
            )

        if not feature_columns:
            raw_errors.append("Feature columns cannot be empty.")
        if preprocessor_obj is None:
            raw_errors.append("Preprocessor could not be initialized.")
        if not str(model_name).strip():
            raw_errors.append("Model key name cannot be empty.")

        chosen_dataset_name = (
            str(ref_entry.get("display_name"))
            if ref_entry is not None
            else "imported_dataset"
        )
        chosen_dataset_id = str(ref_entry.get("dataset_id")) if ref_entry is not None else None
        model_group = (
            "unsupervised"
            if artifact_type == "unsupervised"
            else ("neural_network" if model_name in {"mlp_classifier", "tensorflow_dense", "tensorflow_lstm"} else "supervised")
        )
        candidate_artifact = {
            "type": artifact_type,
            "dataset_name": chosen_dataset_name,
            "dataset_id": chosen_dataset_id,
            "scenario": "imported_unsupervised" if artifact_type == "unsupervised" else "imported_supervised",
            "model_name": str(model_name).strip(),
            "model_group": model_group,
            "target_column": TARGET_COLUMN,
            "feature_columns": feature_columns,
            "preprocessor": preprocessor_obj,
            "model": model_obj,
            "metrics": {
                "accuracy": 0.0,
                "precision_macro": 0.0,
                "recall_macro": 0.0,
                "f1_macro": 0.0,
            },
        }
        if custom_display.strip():
            candidate_artifact["custom_name"] = custom_display.strip()
        if artifact_type == "supervised":
            candidate_artifact["label_encoder"] = label_encoder_obj
        else:
            candidate_artifact["normal_label"] = normal_label_value

    for msg in raw_warnings:
        st.warning(msg)
    if raw_errors:
        for msg in raw_errors:
            st.error(msg)
        return

    assert candidate_artifact is not None
    kind_for_validation = import_kind
    if kind_for_validation == "Auto Detect":
        candidate_name = str(candidate_artifact.get("model_name", "")).strip()
        candidate_type = str(candidate_artifact.get("type", "")).strip().lower()
        if candidate_type == "unsupervised":
            kind_for_validation = "Unsupervised"
        elif candidate_name.startswith("tensorflow_"):
            kind_for_validation = "TensorFlow"
        elif candidate_name in {"mlp_classifier"}:
            kind_for_validation = "Neural Network"
        else:
            kind_for_validation = "Supervised"

    normalized, errors, warnings = _normalize_imported_artifact(
        artifact=candidate_artifact,
        import_kind=kind_for_validation,
        dataset_name_override=dataset_override,
        imported_by=user_id,
        import_source_file=str(uploaded.name),
    )
    for w in warnings:
        st.warning(w)
    if errors:
        for e in errors:
            st.error(e)
        return
    assert normalized is not None

    st.markdown("#### Model Validation Summary")
    st.json(
        {
            "model_name": normalized.get("model_name"),
            "type": normalized.get("type"),
            "model_group": normalized.get("model_group"),
            "dataset_name": normalized.get("dataset_name"),
            "scenario": normalized.get("scenario"),
            "feature_count": len(normalized.get("feature_columns", [])),
            "model_id": normalized.get("model_id"),
            "model_version": normalized.get("model_version"),
            "source": "imported",
        }
    )

    trust_confirm = st.checkbox(
        "I confirm this model is trusted and compatible with this software.",
        value=False,
        key="import_trust_confirm",
    )
    if st.button("Import Model", type="primary", disabled=not trust_confirm):
        try:
            saved_path = _save_imported_artifact(user_id, normalized)
            st.success(f"Model imported successfully: {saved_path.name}")
            st.caption("Imported model is now available in Model Registry, Operations Dashboard, and Inference.")
            write_activity_log(
                user_id,
                "model",
                "import_model",
                "Imported model artifact into registry.",
                target_type="model",
                target_name=str(normalized.get("model_id", saved_path.name)),
                details={
                    "artifact_file": saved_path.name,
                    "model_name": normalized.get("model_name"),
                    "model_group": normalized.get("model_group"),
                    "dataset_name": normalized.get("dataset_name"),
                    "source_file": uploaded.name,
                },
            )
        except Exception as exc:
            st.error(f"Import failed: {exc}")
            write_activity_log(
                user_id,
                "model",
                "import_model",
                "Model import failed.",
                status="error",
                target_type="model",
                target_name=str(uploaded.name),
                details={"error": str(exc), "source_file": uploaded.name},
            )


def show_logs_page(current_user: str) -> None:
    st.subheader("Activity Logs")
    st.caption("Secure audit trail for account actions, dataset/model changes, training, dashboard analysis, and inference.")

    session_marker = f"{current_user}|{current_session_id()}"
    is_unlocked = (
        bool(st.session_state.get("logs_access_granted", False))
        and str(st.session_state.get("logs_access_granted_for", "")) == session_marker
    )

    if not is_unlocked:
        st.warning("Re-enter your password to open logs for this session.")
        with st.form("logs_unlock_form"):
            logs_password = st.text_input("Password", type="password", key="logs_unlock_password")
            unlock_submit = st.form_submit_button("Unlock Logs")
        if unlock_submit:
            ok, msg = verify_user_password(current_user, logs_password)
            if ok:
                st.session_state.logs_access_granted = True
                st.session_state.logs_access_granted_for = session_marker
                st.session_state.logs_access_verified_at = datetime.now().isoformat(timespec="seconds")
                write_activity_log(
                    current_user,
                    "security",
                    "unlock_logs",
                    "Unlocked activity logs view.",
                    target_type="logs",
                    target_name="activity_logs",
                )
                st.success("Logs unlocked.")
                st.rerun()
            else:
                st.error(msg)
        return

    hdr1, hdr2, hdr3 = st.columns([2, 1, 1])
    hdr1.info(f"Verified at: {str(st.session_state.get('logs_access_verified_at', ''))[:19]}")
    if hdr2.button("Refresh", key="logs_refresh_btn"):
        st.rerun()
    if hdr3.button("Lock", key="logs_lock_btn"):
        st.session_state.logs_access_granted = False
        st.session_state.logs_access_granted_for = ""
        st.session_state.pop("logs_access_verified_at", None)
        st.rerun()

    logs_df = load_activity_logs(current_user)
    if logs_df.empty:
        st.info("No activity logs recorded yet.")
        return

    df = logs_df.copy()
    df["details_text"] = df["details"].apply(
        lambda d: json.dumps(d if isinstance(d, dict) else {"value": d}, ensure_ascii=True)
    )
    df["search_blob"] = (
        df["category"].astype(str)
        + " "
        + df["action"].astype(str)
        + " "
        + df["summary"].astype(str)
        + " "
        + df["target_name"].astype(str)
        + " "
        + df["details_text"].astype(str)
    ).str.lower()
    df["is_alert_event"] = (
        df["category"].astype(str).str.lower().eq("alert")
        | df["action"].astype(str).str.lower().str.contains("alert", na=False)
        | df["summary"].astype(str).str.lower().str.contains("critical alert", na=False)
    )

    min_dt = df["created_at_dt"].dropna().min()
    max_dt = df["created_at_dt"].dropna().max()
    if pd.isna(min_dt) or pd.isna(max_dt):
        min_dt = pd.Timestamp(datetime.now().date())
        max_dt = pd.Timestamp(datetime.now().date())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Events", f"{len(df):,}")
    today_rows = int((df["created_at_dt"].dt.date == datetime.now().date()).sum()) if "created_at_dt" in df else 0
    m2.metric("Today", f"{today_rows:,}")
    failure_rows = int((df["status"].astype(str).str.lower() == "error").sum())
    m3.metric("Errors", f"{failure_rows:,}")
    alert_rows = int(df["is_alert_event"].sum())
    m4.metric("Alert Events", f"{alert_rows:,}")
    last_login = df.loc[df["action"].astype(str) == "login", "created_at"].head(1)
    m5.metric("Last Login", str(last_login.iloc[0])[:19] if not last_login.empty else "NA")

    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 1.8])
        start_date = f1.date_input("From", value=min_dt.date(), key="logs_start_date")
        end_date = f2.date_input("To", value=max_dt.date(), key="logs_end_date")
        category_options = ["all"] + sorted(df["category"].dropna().astype(str).unique().tolist())
        category_filter = f3.selectbox("Category", category_options, index=0, key="logs_category_filter")
        search_text = f4.text_input(
            "Search",
            value="",
            help="Search summary, action, target, and details.",
            key="logs_search_text",
        )

        f5, f6, f7, f8 = st.columns([1.2, 1.2, 1.2, 1.2])
        action_options = ["all"] + sorted(df["action"].dropna().astype(str).unique().tolist())
        action_filter = f5.selectbox("Action", action_options, index=0, key="logs_action_filter")
        status_options = ["all"] + sorted(df["status"].dropna().astype(str).unique().tolist())
        status_filter = f6.selectbox("Status", status_options, index=0, key="logs_status_filter")
        start_time = f7.time_input(
            "From time",
            value=datetime.strptime("00:00:00", "%H:%M:%S").time(),
            key="logs_start_time",
        )
        end_time = f8.time_input(
            "To time",
            value=datetime.strptime("23:59:59", "%H:%M:%S").time(),
            key="logs_end_time",
        )

    start_ts = pd.Timestamp(datetime.combine(start_date, start_time))
    end_ts = pd.Timestamp(datetime.combine(end_date, end_time))
    if end_ts < start_ts:
        st.error("End date/time must be after start date/time.")
        return

    filtered = df.copy()
    filtered = filtered[
        filtered["created_at_dt"].isna() | (
            (filtered["created_at_dt"] >= start_ts) & (filtered["created_at_dt"] <= end_ts)
        )
    ]
    if category_filter != "all":
        filtered = filtered[filtered["category"].astype(str) == category_filter]
    if status_filter != "all":
        filtered = filtered[filtered["status"].astype(str) == status_filter]
    if action_filter != "all":
        filtered = filtered[filtered["action"].astype(str) == action_filter]
    if search_text.strip():
        query = search_text.strip().lower()
        filtered = filtered[filtered["search_blob"].str.contains(re.escape(query), na=False)]
    filtered = filtered.sort_values(by="created_at_dt", ascending=False, na_position="last").reset_index(drop=True)

    if filtered.empty:
        st.info("No logs match the current filters.")
        return

    view_mode = st.radio("View", ["Operational", "Detailed"], horizontal=True, index=0, key="logs_view_mode")

    short_df = short_log_view(filtered)
    detailed_df = detailed_log_view(filtered)
    short_df["is_alert_event"] = filtered["is_alert_event"].astype(bool).reset_index(drop=True)
    detailed_df["is_alert_event"] = filtered["is_alert_event"].astype(bool).reset_index(drop=True)

    def _style_alert_row(row: pd.Series) -> list[str]:
        if bool(row.get("is_alert_event", False)):
            return ["background-color: #7f1d1d; color: #ffffff; font-weight: 700;" for _ in row]
        return ["" for _ in row]

    st.caption("Alert events are highlighted in red rows.")
    if view_mode == "Operational":
        short_show = short_df.copy()
        styled_short = short_show.style.apply(_style_alert_row, axis=1)
        st.dataframe(
            styled_short.hide(axis="columns", subset=["is_alert_event"]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        detailed_show = detailed_df.copy()
        styled_detailed = detailed_show.style.apply(_style_alert_row, axis=1)
        st.dataframe(
            styled_detailed.hide(axis="columns", subset=["is_alert_event"]),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Download")
    all_short_df = short_log_view(df)
    dl1, dl2, dl3 = st.columns(3)
    if dl1.download_button(
        "Filtered CSV",
        data=short_df.to_csv(index=False).encode("utf-8"),
        file_name=f"logs_filtered_{current_user}.csv",
        mime="text/csv",
        key="logs_download_filtered_short",
    ):
        write_activity_log(
            current_user,
            "logs",
            "download_logs",
            "Downloaded filtered logs CSV.",
            target_type="logs",
            target_name="filtered_csv",
            details={"rows": int(len(short_df)), "start": start_ts.isoformat(), "end": end_ts.isoformat()},
        )
    if dl2.download_button(
        "Filtered Detailed JSON",
        data=detailed_df.to_json(orient="records", indent=2),
        file_name=f"logs_filtered_{current_user}.json",
        mime="application/json",
        key="logs_download_filtered_detailed",
    ):
        write_activity_log(
            current_user,
            "logs",
            "download_logs",
            "Downloaded filtered logs detailed JSON.",
            target_type="logs",
            target_name="filtered_json",
            details={"rows": int(len(detailed_df)), "start": start_ts.isoformat(), "end": end_ts.isoformat()},
        )
    if dl3.download_button(
        "All Logs CSV",
        data=all_short_df.to_csv(index=False).encode("utf-8"),
        file_name=f"logs_all_{current_user}.csv",
        mime="text/csv",
        key="logs_download_all_short",
    ):
        write_activity_log(
            current_user,
            "logs",
            "download_logs",
            "Downloaded all logs CSV.",
            target_type="logs",
            target_name="all_csv",
        )


def show_multi_model_compare_page(user_id: str) -> None:
    st.subheader("Multi-Model Compare")
    st.caption("Compare up to 3 models side-by-side on the same input data.")

    registry = build_model_registry(list_artifacts(user_id), list_datasets(user_id), user_id)
    if registry.empty:
        st.warning("No models found. Train or import models first.")
        return

    view_df = registry.copy()
    view_df["model_display"] = view_df.apply(
        lambda r: display_model_name(str(r["model_name"]), r.get("custom_name")),
        axis=1,
    )
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.0, 1.0])
    family_filter = f1.selectbox(
        "Model category",
        ["all", "supervised", "neural_network", "tensorflow", "unsupervised"],
        index=0,
        key="mmc_family_filter",
    )
    ds_opts = ["all"] + sorted(view_df["dataset_name"].dropna().astype(str).unique().tolist())
    ds_filter = f2.selectbox("Dataset", ds_opts, index=0, key="mmc_ds_filter")
    source_filter = f3.selectbox("Source", ["all", "trained", "imported"], index=0, key="mmc_source_filter")
    sort_by = f4.selectbox("Sort", ["latest", "best_f1", "best_accuracy"], index=0, key="mmc_sort")

    filtered = view_df.copy()
    if family_filter != "all":
        filtered = filtered[filtered["model_family"] == family_filter]
    if ds_filter != "all":
        filtered = filtered[filtered["dataset_name"] == ds_filter]
    if source_filter != "all":
        filtered = filtered[filtered["model_source"] == source_filter]
    sort_col = {"latest": "created_at_dt", "best_f1": "f1_macro", "best_accuracy": "accuracy"}[sort_by]
    filtered = filtered.sort_values(by=sort_col, ascending=False, na_position="last").reset_index(drop=True)
    if filtered.empty:
        st.warning("No models match current filters.")
        return

    option_map = {
        (
            f"{r['model_id']} | {r['model_display']} | ds={r['dataset_name']} "
            f"| f1={float(r['f1_macro']):.2f} | acc={float(r['accuracy']):.2f}"
        ): str(r["artifact_path"])
        for _, r in filtered.iterrows()
    }
    selected_labels = st.multiselect(
        "Select 1 to 3 models",
        list(option_map.keys()),
        default=list(option_map.keys())[: min(2, len(option_map))],
        key="mmc_selected_models",
    )
    if len(selected_labels) > 3:
        st.warning("Please select at most 3 models.")
        return

    src_mode = st.radio(
        "Input source",
        ["Upload CSV/TXT", "Use registered dataset"],
        horizontal=True,
        key="mmc_input_mode",
    )
    input_df = None
    input_name = "input"
    if src_mode == "Upload CSV/TXT":
        up = st.file_uploader("Upload input file", type=["csv", "txt"], key="mmc_upload")
        txt_label_choice = None
        if up is not None and Path(str(up.name)).suffix.lower() == ".txt":
            txt_label_choice = st.selectbox(
                "TXT label (optional)",
                ["none"] + SUPER_LABEL_SEQUENCE,
                index=0,
                key="mmc_txt_label",
            )
        if up is not None:
            try:
                input_df, input_name = parse_csv_or_txt_upload(
                    up,
                    txt_label=None if txt_label_choice in {None, "none"} else txt_label_choice,
                )
            except Exception as exc:
                st.error(f"Input parse failed: {exc}")
    else:
        ds_rows = list_datasets(user_id)
        if ds_rows:
            ds_options = {dataset_label(d): d for d in ds_rows}
            selected_ds = st.selectbox("Select dataset", list(ds_options.keys()), key="mmc_ds_select")
            ds_entry = ds_options[selected_ds]
            input_df = load_dataset(ds_entry["file_path"])
            input_name = str(ds_entry.get("display_name", ds_entry.get("name", "dataset")))
        else:
            st.info("No registered dataset available.")

    if input_df is not None:
        input_df, _ = apply_optional_time_window_selector(
            input_df,
            key_prefix="mmc_input",
            label_text="Select particular time window for compare input",
        )
        st.caption(f"Input: {input_name} | shape: {input_df.shape[0]} x {input_df.shape[1]}")
    if st.button("Run Multi-Model Compare", type="primary", key="mmc_run_btn"):
        if not selected_labels:
            st.error("Select at least one model.")
        elif input_df is None:
            st.error("Provide input data first.")
        elif input_df.empty:
            st.error("Input data is empty after time filtering. Adjust time range and retry.")
        else:
            selected_paths = [option_map[x] for x in selected_labels]
            total = len(selected_paths)
            progress = st.progress(0.0)
            status = st.empty()
            started = datetime.now()
            run_token = datetime.now().strftime("%Y%m%d_%H%M%S")
            results: list[dict] = []
            for i, path in enumerate(selected_paths, start=1):
                p = Path(path)
                try:
                    artifact = load_artifact(path)
                    validation = validate_inference_dataframe(input_df, artifact.get("feature_columns", []))
                    if not validation.is_valid:
                        results.append(
                            {
                                "artifact_path": path,
                                "artifact": artifact,
                                "error": "; ".join(validation.errors),
                            }
                        )
                        continue
                    out_df, has_time = run_dashboard_inference(artifact, input_df, progress_callback=None)
                    results.append(
                        {
                            "artifact_path": path,
                            "artifact": artifact,
                            "result_df": out_df,
                            "has_time": has_time,
                            "error": "",
                        }
                    )
                except Exception as exc:
                    results.append({"artifact_path": path, "error": str(exc)})
                progress.progress(i / max(total, 1))
                elapsed = (datetime.now() - started).total_seconds()
                eta = (elapsed / i) * (total - i) if i > 0 else 0.0
                status.info(f"Processed {i}/{total} models | Elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

            progress.progress(1.0)
            status.success("Multi-model comparison completed.")
            st.session_state["mmc_results"] = results
            st.session_state["mmc_run_token"] = run_token
            st.session_state["mmc_input_name"] = input_name
            write_activity_log(
                user_id,
                "operations",
                "multi_model_compare",
                "Ran side-by-side comparison for multiple models.",
                target_type="dataset",
                target_name=input_name,
                details={"models": len(selected_paths), "rows": int(len(input_df))},
            )

    mmc_results = st.session_state.get("mmc_results")
    run_token = str(st.session_state.get("mmc_run_token", "na"))
    if isinstance(mmc_results, list) and mmc_results:
        valid_results = [r for r in mmc_results if isinstance(r, dict) and isinstance(r.get("result_df"), pd.DataFrame)]
        if not valid_results:
            st.warning("No valid model outputs. Check selected model/data compatibility.")
            for r in mmc_results:
                if r.get("error"):
                    st.error(str(r["error"]))
            return

        summary_rows: list[dict[str, str | float]] = []
        col_count = min(max(len(valid_results), 1), 3)
        cols = st.columns(col_count)
        for idx, payload in enumerate(valid_results[:3]):
            artifact = payload["artifact"]
            out_df = payload["result_df"]
            has_time = bool(payload.get("has_time", False))
            model_name = display_model_name(str(artifact.get("model_name", "model")), artifact.get("custom_name"))
            model_id = str(artifact.get("model_id", Path(str(payload.get("artifact_path", ""))).name))
            key_prefix = f"mmc_grid_{idx}_{run_token}"

            with cols[idx]:
                st.markdown(f"### {model_name}")
                st.caption(model_id)
                health_preview = dashboard_health_index(out_df)
                if health_preview <= 50.0:
                    render_inline_alert_banner(
                        title="CRITICAL ALERT",
                        message=f"{model_name}: Health Index {health_preview:.2f}% (<= 50).",
                        event_key=f"mmc|{run_token}|{model_id}",
                        duration_ms=5000,
                    )
                    st.error(f"Critical condition detected for {model_name} (Health Index {health_preview:.2f}%).")
                summary = render_prediction_diagnostics_panel(
                    out_df,
                    has_time,
                    artifact,
                    key_prefix=key_prefix,
                    title=None,
                    include_download=False,
                )
                health_idx = float(summary.get("health_index", health_preview))
                summary_rows.append(
                    {
                        "model_id": model_id,
                        "model": model_name,
                        "health_index": health_idx,
                        "fault_ratio": float(summary.get("fault_ratio", 0.0)),
                        "unknown_ratio": float(summary.get("unknown_ratio", 0.0)),
                        "avg_confidence": float(summary.get("avg_confidence", np.nan)),
                        "dominant_fault": str(summary.get("dominant_fault", "NA")),
                    }
                )

        summary_df = pd.DataFrame(summary_rows).sort_values(by="health_index", ascending=False)
        summary_view = summary_df.copy()
        summary_view["health_index"] = summary_view["health_index"].map(lambda x: f"{float(x):.2f}%")
        summary_view["fault_ratio"] = summary_view["fault_ratio"].map(lambda x: f"{float(x) * 100.0:.2f}%")
        summary_view["unknown_ratio"] = summary_view["unknown_ratio"].map(lambda x: f"{float(x) * 100.0:.2f}%")
        summary_view["avg_confidence"] = summary_view["avg_confidence"].map(
            lambda x: "-" if pd.isna(x) else f"{float(x):.2f}"
        )
        summary_view = summary_view[
            ["model", "health_index", "fault_ratio", "unknown_ratio", "avg_confidence", "dominant_fault"]
        ].rename(
            columns={
                "model": "Model",
                "health_index": "Health Index",
                "fault_ratio": "Fault Ratio",
                "unknown_ratio": "Unknown Ratio",
                "avg_confidence": "Avg Confidence",
                "dominant_fault": "Dominant Fault",
            }
        )
        st.markdown("### Comparison Summary")
        st.dataframe(summary_view, use_container_width=True, hide_index=True)

        cmp_fig = px.bar(
            summary_df,
            x="model",
            y="health_index",
            color="model",
            title="Health Index Comparison",
            text=summary_df["health_index"].map(lambda x: f"{x:.2f}%"),
        )
        cmp_fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(cmp_fig, use_container_width=True, key=f"mmc_summary_chart_{run_token}")

        png_bytes = figure_to_png_bytes(cmp_fig)
        d1, d2, d3 = st.columns(3)
        st.caption(f"Downloads from these buttons are saved to: `{Path.home() / 'Downloads'}`")
        if png_bytes is not None:
            d1.download_button(
                "Download Snapshot PNG",
                data=png_bytes,
                file_name=f"multi_model_compare_{run_token}.png",
                mime="image/png",
                key=f"mmc_snapshot_png_{run_token}",
            )
        else:
            d1.info("PNG export requires `kaleido` package.")
        d2.download_button(
            "Download Summary CSV",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name=f"multi_model_compare_{run_token}.csv",
            mime="text/csv",
            key=f"mmc_summary_csv_{run_token}",
        )
        d3.download_button(
            "Download Chart HTML",
            data=cmp_fig.to_html(include_plotlyjs="cdn").encode("utf-8"),
            file_name=f"multi_model_compare_{run_token}.html",
            mime="text/html",
            key=f"mmc_summary_html_{run_token}",
        )

        st.markdown("### Focus View")
        focus_options = {
            f"{r['model']} | {r['model_id']}": i
            for i, r in enumerate(summary_rows[:3])
        }
        selected_focus = st.selectbox("Select model for full-width diagnostics", list(focus_options.keys()), key="mmc_focus_select")
        focus_idx = int(focus_options[selected_focus])
        if 0 <= focus_idx < len(valid_results):
            payload = valid_results[focus_idx]
            artifact = payload["artifact"]
            out_df = payload["result_df"]
            has_time = bool(payload.get("has_time", False))
            render_prediction_diagnostics_panel(
                out_df,
                has_time,
                artifact,
                key_prefix=f"mmc_focus_{focus_idx}_{run_token}",
                title="Focused Model Diagnostics",
                include_download=True,
            )


def show_help_page() -> None:
    st.subheader("Help Center")
    st.caption("Detailed operating guide for every section in this application.")

    t1, t2, t3, t4, t5, t6, t7, t8 = st.tabs(
        [
            "Quick Start",
            "Account & Access",
            "Data Flow",
            "Training Flow",
            "Super Training (63)",
            "Operations & Compare",
            "Model Mgmt / Import / Downloads",
            "Logs / Alert / Support",
        ]
    )

    with t1:
        st.markdown("### What This Software Does")
        st.markdown("- Converts TXT vibration logs to model-ready CSV.")
        st.markdown("- Registers datasets, trains multiple model families, and compares performance.")
        st.markdown("- Runs inference and operational diagnostics locally on your device.")
        st.markdown("- Manages models, versions, reports, bundles, and audit logs.")
        st.markdown("### Full Navigation Map")
        st.markdown("- `Home`: project summary and usage direction.")
        st.markdown("- `TXT Converter`: TXT to CSV conversion with time window selection.")
        st.markdown("- `Data Registry`: register/rename/delete datasets and append new batches.")
        st.markdown("- `Data Analysis`: detailed dataset profiling, registry matching, and K-Means quality diagnostics.")
        st.markdown("- `R&D Lab`: old vs new diagnostics, drift, similarity, mismatch checks.")
        st.markdown("- `Training Lab`: standard supervised/neural/unsupervised training.")
        st.markdown("- `Super Training`: 63-combination heavy training workspace.")
        st.markdown("- `Model Registry`: inventory, sort/filter, rename/delete, export bundle.")
        st.markdown("- `Import Model`: import external artifacts/bundles into this app.")
        st.markdown("- `Operations Dashboard`: single/fleet operational diagnostics.")
        st.markdown("- `Multi-Model Compare`: compare 1-3 models side-by-side.")
        st.markdown("- `Inference`: run selected model on unseen data and inspect outputs.")
        st.markdown("- `Reports & Downloads`: download datasets, artifacts, reports.")
        st.markdown("- `Logs`: auditable activity logs with filters and downloads.")
        st.markdown("- `Help`: complete usage reference and troubleshooting.")
        st.markdown("### Recommended End-to-End Workflow")
        st.markdown("- `1.` Convert TXT if needed in TXT Converter.")
        st.markdown("- `2.` Register dataset in Data Registry.")
        st.markdown("- `3.` Run Data Analysis for profile/matching/clustering checks.")
        st.markdown("- `4.` Validate behavior in R&D Lab.")
        st.markdown("- `5.` Train in Training Lab or Super Training.")
        st.markdown("- `6.` Review models in Model Registry.")
        st.markdown("- `7.` Run production-like checks in Operations Dashboard.")
        st.markdown("- `8.` Use Inference/Multi-Model Compare for deeper checks.")
        st.markdown("- `9.` Export reports/bundles and monitor Logs.")

    with t2:
        st.markdown("### Login / Signup / Password")
        st.markdown("- Login uses your created local account.")
        st.markdown("- Signup requires signup passcode (`Pumpdata@123`).")
        st.markdown("- Forgot password flow requires reset passcode (`321@Datapump`).")
        st.markdown("- Password reset is tied to your login ID.")
        st.markdown("### Common Access Issues")
        st.markdown("- Remove leading/trailing spaces in login ID.")
        st.markdown("- Check Caps Lock.")
        st.markdown("- Ensure correct signup/reset passcode.")
        st.markdown("- Restart Streamlit app once if UI state is stale.")

    with t3:
        st.markdown("### TXT Converter")
        st.markdown("- Upload one or multiple `.txt` files.")
        st.markdown("- Optional: apply time slider/manual time window selection.")
        st.markdown("- Optional: set label while converting.")
        st.markdown("- Output can be downloaded or directly registered as dataset.")
        st.markdown("### Data Registry")
        st.markdown("- Register CSV dataset with display name/versioning.")
        st.markdown("- `Auto-train all sections after register` is optional and can stay unchecked.")
        st.markdown("- Manage datasets: sort, rename, delete.")
        st.markdown("- Add new CSV batch to existing dataset with validation checks.")
        st.markdown("- Sync artifact dataset labels after rename if old artifacts still show old dataset name.")
        st.markdown("### Data Analysis")
        st.markdown("- Upload CSV/TXT or select a registered dataset for detailed analysis.")
        st.markdown("- Auto-check similarity with all registered datasets.")
        st.markdown("- If a strong match is found, advanced drift diagnostics are enabled.")
        st.markdown("- K-Means auto-detects best K using silhouette search.")
        st.markdown("- Shows K search table/chart, cluster purity, cluster-fault profile, and fault-to-cluster overlap table.")
        st.markdown("### R&D Lab")
        st.markdown("- Compare old baseline dataset vs new data.")
        st.markdown("- Check label distribution, drift, label continuity, mismatch matrix.")
        st.markdown("- Use this before training to understand pattern shift.")

    with t4:
        st.markdown("### Training Lab (Main)")
        st.markdown("- Choose dataset and fixed target column `Label`.")
        st.markdown("- Select model groups:")
        st.markdown("`Supervised` Random Forest, Decision Tree, KNN, XGBoost, CatBoost")
        st.markdown("`Neural Network` MLP, TensorFlow Dense, TensorFlow LSTM")
        st.markdown("`Unsupervised` Isolation Forest, One-Class SVM, K-Means")
        st.markdown("- Choose run mode:")
        st.markdown("`Train all available models` or `Train selected models only`")
        st.markdown("- Optional: Manual hyperparameter tuning via JSON per model.")
        st.markdown("- Outputs include leaderboard, metrics, fit health, and downloadable report.")
        st.markdown("### Training Quality Fields")
        st.markdown("- `accuracy`, `f1_macro`, `precision_macro`, `recall_macro`.")
        st.markdown("- `train_f1_macro` and `generalization_gap` for overfit/underfit check.")
        st.markdown("- `cv_f1_mean` and `cv_f1_std` when CV is enabled.")
        st.markdown("- `fit_health`: healthy, overfit_risk, underfit_risk, unstable_cv.")

    with t5:
        st.markdown("### Super Training Workspace")
        st.markdown("- Purpose: train 63 fault-combination models (`2^6 - 1`).")
        st.markdown("- Groups by combination size:")
        st.markdown("Size 1: 6, Size 2: 15, Size 3: 20, Size 4: 15, Size 5: 6, Size 6: 1.")
        st.markdown("- Uses isolated storage (separate from main training artifacts).")
        st.markdown("### Super Data Registry / Super R&D")
        st.markdown("- Register separate datasets for heavy super runs.")
        st.markdown("- Super R&D includes distribution/correlation and old-vs-new label mix.")
        st.markdown("### Super Operational Compare")
        st.markdown("- Super Model Manager filters by algorithm/dataset/group size.")
        st.markdown("- Model list uses compact IDs (`SM-001`, `SM-002`, ...) to avoid long-name confusion.")
        st.markdown("- Two view modes:")
        st.markdown("`Active Model Dashboard` run one selected super model like operational dashboard")
        st.markdown("`Batch Compare` run all filtered super models and rank best performers")
        st.markdown("- Score priority uses accuracy/f1 when labels exist, confidence fallback otherwise.")
        st.markdown("- Super Operational Compare now includes detailed fault diagnostics with pie/bar fault-percentage view.")
        st.markdown("### Super Inference / Super Downloads")
        st.markdown("- Super Inference: test one selected super model deeply on unseen data.")
        st.markdown("- Super Downloads: download all XGBoost, all TensorFlow, or combined ZIP.")

    with t6:
        st.markdown("### Operations Dashboard")
        st.markdown("- Model manager controls category/dataset/source/sort.")
        st.markdown("- Use active model switch for instant model change.")
        st.markdown("- Supports single pump and fleet (multiple CSV).")
        st.markdown("- Shows health index, confidence, fault distribution, trend plots.")
        st.markdown("- Shows dominant feature for detected dominant fault so trend shifts can be tracked across uploads.")
        st.markdown("### Multi-Model Compare")
        st.markdown("- Compare up to 3 models side-by-side on same input.")
        st.markdown("- Per-grid diagnostics and per-grid critical alert handling.")
        st.markdown("- Snapshot and summary downloads are available.")
        st.markdown("### Inference")
        st.markdown("- Select one model and run unseen input quickly.")
        st.markdown("- Manage selected model (rename/delete) directly in this page.")
        st.markdown("- Download prediction output for audit/use in external tools.")

    with t7:
        st.markdown("### Model Registry")
        st.markdown("- Track latest, best accuracy, best unseen pass rate.")
        st.markdown("- Filter by family/scenario/dataset/source and sort by key metrics.")
        st.markdown("- Rename/delete one or multiple models.")
        st.markdown("- Export model bundle (`.zip`) including metadata and required files.")
        st.markdown("### Import Model")
        st.markdown("- Supports full artifact (`.pkl/.joblib`) and bundle (`.zip`).")
        st.markdown("- Raw model import also supported with validation and reconstruction.")
        st.markdown("- Imported models are tagged by source and appear in all model selectors.")
        st.markdown("### Reports & Downloads")
        st.markdown("- Download training reports (CSV/JSON).")
        st.markdown("- Download datasets, artifacts, and bundles.")
        st.markdown("- Use this for handover to teammates or deployment packaging.")

    with t8:
        st.markdown("### Logs")
        st.markdown("- Requires password re-check for security.")
        st.markdown("- Tracks login/logout, dataset changes, training, inference, imports, dashboard actions.")
        st.markdown("- Filter by date/category/status and download filtered/full exports.")
        st.markdown("### Alert Mode")
        st.markdown("- Health-index based critical alert trigger.")
        st.markdown("- Rule: Health Index `<= 50` triggers critical alert behavior.")
        st.markdown("- You can independently enable visual red alert and siren sound.")

        alert_mode_checked = st.checkbox(
            "Enable Alert Trigger (Health Index <= 50)",
            value=bool(st.session_state.get("alert_mode_enabled", True)),
            key="alert_mode_help_toggle",
            help="Master switch for health-index based critical alerts.",
        )
        alert_visual_checked = st.checkbox(
            "Enable Red Alert Visual",
            value=bool(st.session_state.get("alert_visual_enabled", True)),
            key="alert_visual_help_toggle",
            help="Shows red critical alert visual when alert condition is met.",
        )
        alert_sound_checked = st.checkbox(
            "Enable Alert Sound",
            value=bool(st.session_state.get("alert_sound_enabled", True)),
            key="alert_sound_help_toggle",
            help="Plays siren audio when alert condition is met.",
        )

        st.session_state.alert_mode_enabled = bool(alert_mode_checked)
        st.session_state.alert_visual_enabled = bool(alert_visual_checked)
        st.session_state.alert_sound_enabled = bool(alert_sound_checked)

        trigger_status = "ON" if bool(st.session_state.get("alert_mode_enabled", True)) else "OFF"
        visual_status = "ON" if bool(st.session_state.get("alert_visual_enabled", True)) else "OFF"
        sound_status = "ON" if bool(st.session_state.get("alert_sound_enabled", True)) else "OFF"
        st.info(
            f"Alert Trigger: {trigger_status} | Visual: {visual_status} | Sound: {sound_status}"
        )

        st.markdown("### Support")
        st.markdown("- For login/sign-up/reset issues: contact **Jiten Advani** on Teams.")
        st.markdown("- For feature questions, bug reports, or workflow clarifications: contact **Jiten Advani** on Teams.")

    st.divider()
    st.warning("If any issue is unresolved, contact **Jiten Advani** on Teams.")


def show_model_registry_page(user_id: str) -> None:
    st.subheader("Model Registry")
    st.caption("Track all trained/imported models across runs and export deployment bundles by category.")

    registry_df = build_model_registry(list_artifacts(user_id), list_datasets(user_id), user_id)
    if registry_df.empty:
        st.info("No trained model artifacts available yet.")
        return

    view_df = registry_df.copy()
    view_df["model_display"] = view_df.apply(
        lambda r: display_model_name(str(r["model_name"]), r.get("custom_name")),
        axis=1,
    )

    latest = view_df.iloc[0]
    most_data = view_df.sort_values(by="dataset_rows", ascending=False).iloc[0]
    best_accuracy = view_df.sort_values(by="accuracy", ascending=False).iloc[0]
    seen_df = view_df.dropna(subset=["unseen_pass_rate"])
    best_unseen = seen_df.sort_values(by="unseen_pass_rate", ascending=False).iloc[0] if not seen_df.empty else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Model", latest["model_display"])
    c2.metric("Most Data Model", most_data["model_display"], delta=f"rows {int(most_data['dataset_rows'])}")
    c3.metric("Best Accuracy", best_accuracy["model_display"], delta=f"{float(best_accuracy['accuracy']):.2f}")
    if best_unseen is not None:
        c4.metric("Best Unseen Pass", best_unseen["model_display"], delta=f"{float(best_unseen['unseen_pass_rate']):.2%}")
    else:
        c4.metric("Best Unseen Pass", "No inference logs yet")

    family_filter = st.selectbox(
        "Model category",
        ["all", "supervised", "neural_network", "tensorflow", "unsupervised"],
        index=0,
        key="registry_family_filter",
    )
    scenario_options = ["all"] + sorted(view_df["scenario"].dropna().astype(str).unique().tolist())
    scenario_filter = st.selectbox("Scenario", scenario_options, index=0, key="registry_scenario_filter")
    dataset_filter_options = ["all"] + sorted(view_df["dataset_name"].dropna().astype(str).unique().tolist())
    dataset_filter = st.selectbox(
        "Dataset",
        dataset_filter_options,
        index=0,
        key="registry_dataset_filter",
    )
    source_filter = st.selectbox(
        "Model source",
        ["all", "trained", "imported"],
        index=0,
        key="registry_source_filter",
    )
    sort_by = st.selectbox(
        "Sort by",
        ["created_at_dt", "accuracy", "f1_macro", "dataset_rows", "unseen_pass_rate", "model_source"],
        index=0,
        key="registry_sort",
    )
    sort_asc = st.checkbox("Ascending sort", value=False, key="registry_sort_asc")

    filtered = view_df.copy()
    if family_filter != "all":
        filtered = filtered[filtered["model_family"] == family_filter]
    if scenario_filter != "all":
        filtered = filtered[filtered["scenario"] == scenario_filter]
    if dataset_filter != "all":
        filtered = filtered[filtered["dataset_name"] == dataset_filter]
    if source_filter != "all":
        filtered = filtered[filtered["model_source"] == source_filter]
    filtered = filtered.sort_values(by=sort_by, ascending=sort_asc, na_position="last").reset_index(drop=True)

    if filtered.empty:
        st.info("No models match the current registry filters.")
        return

    st.markdown("### Model Inventory")
    st.dataframe(
        filtered[
            [
                "model_id",
                "model_display",
                "model_version",
                "model_family",
                "model_source",
                "primary_export_extension",
                "scenario",
                "dataset_name",
                "dataset_rows",
                "accuracy",
                "f1_macro",
                "train_f1_macro",
                "generalization_gap",
                "cv_f1_mean",
                "cv_f1_std",
                "fit_health",
                "fit_seconds",
                "unseen_pass_rate",
                "inference_runs",
                "created_at",
                "artifact_file",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Import History")
    imported_df = view_df[view_df["model_source"] == "imported"].copy()
    if imported_df.empty:
        st.caption("No imported models yet.")
    else:
        ih1, ih2 = st.columns([1.2, 1.0])
        import_hist_sort = ih1.selectbox(
            "Import history sort by",
            ["imported_at", "created_at_dt", "dataset_name", "model_display"],
            index=0,
            key="registry_import_history_sort",
        )
        import_hist_asc = ih2.checkbox("Ascending import history", value=False, key="registry_import_history_asc")
        imported_df = imported_df.sort_values(
            by=import_hist_sort,
            ascending=import_hist_asc,
            na_position="last",
        ).reset_index(drop=True)
        st.dataframe(
            imported_df[
                [
                    "imported_at",
                    "imported_by",
                    "import_source_file",
                    "model_display",
                    "model_id",
                    "model_family",
                    "dataset_name",
                    "created_at",
                    "artifact_file",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Best by Category")
    best_by_family = (
        filtered.sort_values(by="f1_macro", ascending=False)
        .groupby("model_family", as_index=False)
        .first()[["model_family", "model_display", "accuracy", "f1_macro", "artifact_path"]]
    )
    st.dataframe(best_by_family, use_container_width=True, hide_index=True)

    options = {
        (
            f"{r['model_id']} | {r['model_display']} | ds={r['dataset_name']} "
            f"| F1={float(r['f1_macro']):.2f} | {str(r['created_at'])[:19]}"
        ): r["artifact_path"]
        for _, r in filtered.iterrows()
    }
    selected_label = st.selectbox("Export model bundle", list(options.keys()), key="registry_export_select")
    selected_path = options[selected_label]
    selected_row = filtered[filtered["artifact_path"] == selected_path].iloc[0]
    if str(selected_row["model_name"]).startswith("tensorflow_"):
        st.caption(
            "Bundle contents (TensorFlow): `model.keras`, `model.h5`, `preprocessor.pkl`, `scaler.pkl`, "
            "`feature_columns.json`, `metadata.json`, `full_artifact.pkl`"
        )
    else:
        st.caption(
            "Bundle contents (General): `model.pkl`, `preprocessor.pkl`, `scaler.pkl`, "
            "`feature_columns.json`, `metadata.json`, `full_artifact.pkl`"
        )
    if st.button("Prepare Bundle (.zip)", key="prepare_bundle_btn"):
        try:
            export_progress = st.progress(0)
            export_status = st.empty()
            export_start = datetime.now()

            def on_export_progress(current: int, total: int, message: str) -> None:
                total = max(total, 1)
                export_progress.progress(min(current / total, 1.0))
                elapsed = (datetime.now() - export_start).total_seconds()
                eta_sec = (elapsed / current) * (total - current) if current > 0 else 0.0
                export_status.info(
                    f"Export {current}/{total}: {message} | Elapsed {elapsed:.0f}s | ETA {eta_sec:.0f}s"
                )

            zip_path = export_model_bundle(selected_path, user_id=user_id, progress_callback=on_export_progress)
            st.success(f"Bundle prepared: {zip_path.name}")
            export_progress.progress(1.0)
            export_elapsed = (datetime.now() - export_start).total_seconds()
            export_status.success(f"Bundle ready in {export_elapsed:.0f}s")
            write_activity_log(
                user_id,
                "model",
                "export_bundle",
                "Prepared model deployment bundle.",
                target_type="model",
                target_name=str(selected_row.get("model_id", Path(selected_path).name)),
                details={
                    "bundle_file": zip_path.name,
                    "dataset_name": selected_row.get("dataset_name"),
                    "model_family": selected_row.get("model_family"),
                    "elapsed_seconds": round(export_elapsed, 2),
                },
            )
            st.download_button(
                "Download Selected Bundle",
                data=zip_path.read_bytes(),
                file_name=zip_path.name,
                mime="application/zip",
                key=f"bundle_dl_{Path(selected_path).stem}",
            )
        except Exception as exc:
            st.error(f"Bundle export failed: {exc}")
            write_activity_log(
                user_id,
                "model",
                "export_bundle",
                "Model bundle export failed.",
                status="error",
                target_type="model",
                target_name=str(selected_row.get("model_id", Path(selected_path).name)),
                details={"error": str(exc)},
            )

    st.markdown("### Manage Saved Models")
    manage_df = filtered.copy()
    ms1, ms2, ms3 = st.columns([1.4, 1.1, 1.0])
    manage_dataset_options = ["all"] + sorted(manage_df["dataset_name"].dropna().astype(str).unique().tolist())
    manage_dataset_filter = ms1.selectbox(
        "Manage list dataset filter",
        manage_dataset_options,
        index=0,
        key="registry_manage_dataset_filter",
    )
    manage_sort_by = ms2.selectbox(
        "Manage list sort by",
        ["dataset_name", "model_version", "created_at_dt", "model_display", "model_source"],
        index=1,
        key="registry_manage_sort_by",
    )
    manage_sort_asc = ms3.checkbox("Ascending", value=False, key="registry_manage_sort_asc")

    if manage_dataset_filter != "all":
        manage_df = manage_df[manage_df["dataset_name"] == manage_dataset_filter]
    manage_df = manage_df.sort_values(by=manage_sort_by, ascending=manage_sort_asc, na_position="last").reset_index(drop=True)
    if manage_df.empty:
        st.info("No models available for current manage filters.")
        return

    manage_options = {
        (
            f"{r['model_id']} | {r['model_display']} | ds={r['dataset_name']} "
            f"| {r['model_source']} | v{int(r['model_version']):03d} | {str(r['created_at'])[:19]}"
        ): r["artifact_path"]
        for _, r in manage_df.iterrows()
    }
    manage_label = st.selectbox("Select model to rename/delete", list(manage_options.keys()), key="registry_manage_select")
    manage_path = manage_options[manage_label]
    manage_row = manage_df[manage_df["artifact_path"] == manage_path].iloc[0]
    rename_value = st.text_input(
        "New model display name",
        value=str(manage_row.get("model_display", "")),
        key="registry_rename_model_name",
    )
    c1, c2 = st.columns(2)
    if c1.button("Rename Model", key="registry_rename_model_btn"):
        ok, msg = rename_artifact_display_name(manage_path, rename_value)
        if ok:
            write_activity_log(
                user_id,
                "model",
                "rename_model",
                "Renamed saved model.",
                target_type="model",
                target_name=str(manage_row.get("model_id", Path(manage_path).name)),
                details={"new_display_name": rename_value, "dataset_name": manage_row.get("dataset_name")},
            )
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

    confirm_delete = st.checkbox(
        "Confirm delete selected model artifact",
        value=False,
        key="registry_delete_model_confirm",
    )
    if c2.button("Delete Model", key="registry_delete_model_btn", disabled=not confirm_delete):
        ok, msg = delete_artifact(manage_path)
        if ok:
            write_activity_log(
                user_id,
                "model",
                "delete_model",
                "Deleted saved model.",
                target_type="model",
                target_name=str(manage_row.get("model_id", Path(manage_path).name)),
                details={"dataset_name": manage_row.get("dataset_name"), "artifact_path": manage_path},
            )
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

    st.markdown("#### Bulk Delete Models")
    bulk_df = manage_df[
        ["model_id", "model_display", "dataset_name", "model_version", "created_at", "artifact_path"]
    ].copy()
    bulk_df.insert(0, "select", False)
    edited_bulk = st.data_editor(
        bulk_df,
        hide_index=True,
        use_container_width=True,
        key="registry_bulk_delete_editor",
        column_config={
            "select": st.column_config.CheckboxColumn("Select", default=False),
            "model_id": "Model ID",
            "model_display": "Model",
            "dataset_name": "Dataset",
            "model_version": "Version",
            "created_at": "Created At",
            "artifact_path": "Artifact Path",
        },
        disabled=["model_id", "model_display", "dataset_name", "model_version", "created_at", "artifact_path"],
    )

    selected_bulk = edited_bulk[edited_bulk["select"] == True].copy()
    selected_count = int(len(selected_bulk))
    if selected_count == 0:
        st.caption("Select one or more models above to bulk delete.")
    else:
        selected_names = [
            (
                f"{row['model_display']} | {row['model_id']} | "
                f"ds={row['dataset_name']} | v{int(row['model_version']):03d}"
            )
            for _, row in selected_bulk.iterrows()
        ]
        st.markdown("Selected models for delete:")
        for name in selected_names:
            st.write(f"- {name}")

        requires_typed_confirm = selected_count > 1
        if requires_typed_confirm:
            st.warning(
                f"You selected {selected_count} models. This will permanently delete all selected model files."
            )
            typed_confirm = st.text_input(
                "Type `DELETE` to confirm deleting the selected models",
                key="registry_bulk_delete_confirm_text",
            )
            can_delete_bulk = typed_confirm.strip().upper() == "DELETE"
        else:
            can_delete_bulk = True

        if st.button(
            f"Delete Selected Models ({selected_count})",
            key="registry_bulk_delete_btn",
            disabled=not can_delete_bulk,
        ):
            selected_model_ids = [str(row["model_id"]) for _, row in selected_bulk.iterrows()]
            deleted = 0
            failed: list[str] = []
            for _, row in selected_bulk.iterrows():
                ok, msg = delete_artifact(str(row["artifact_path"]))
                if ok:
                    deleted += 1
                else:
                    failed.append(msg)
            if deleted > 0:
                write_activity_log(
                    user_id,
                    "model",
                    "bulk_delete_models",
                    "Deleted multiple saved models.",
                    target_type="model",
                    target_name=", ".join(selected_model_ids[:5]) + (" ..." if len(selected_model_ids) > 5 else ""),
                    details={"deleted_count": int(deleted), "selected_model_ids": selected_model_ids},
                )
                st.success(f"Deleted {deleted} model(s).")
            if failed:
                write_activity_log(
                    user_id,
                    "model",
                    "bulk_delete_models",
                    "Bulk delete had failures.",
                    status="error",
                    target_type="model",
                    target_name="bulk_delete",
                    details={"deleted_count": int(deleted), "errors": failed, "selected_model_ids": selected_model_ids},
                )
                st.error("Some deletes failed: " + " | ".join(failed))
            st.rerun()


def show_rnd_lab(user_id: str) -> None:
    st.subheader("R&D Pattern Lab")
    st.caption(
        "Default baseline is Vibration_19param_Default.csv. Every new data check is compared to baseline and latest upload."
    )
    with st.expander("How to read this R&D Lab", expanded=False):
        st.write("1. Quick Summary tab: simple scores and status for each label.")
        st.write("2. Detailed Diagnostics tab: centroid logic, mismatch rows, drift, and feature changes.")
        st.write("3. Match percentages: higher is better.")
        st.write("4. `Same Label Continuity` is centroid-level (one prototype per label).")
        st.write("5. `Given vs Matched` heatmap is row-level (every row is checked).")
        st.write("6. Risk signal combines continuity, mismatch rate, and drift into LOW/MEDIUM/HIGH.")

    baseline_entry = ensure_default_baseline_dataset(user_id)
    if baseline_entry is None:
        st.error(
            "Default baseline file `Vibration_19param_Default.csv` not found in project root. "
            "Place it there to use the R&D Lab baseline workflow."
        )
        return

    datasets = list_datasets(user_id)
    baseline_df = load_dataset(baseline_entry["file_path"])
    st.info(f"Fixed baseline: {dataset_label(baseline_entry)}")

    use_mapping = True
    st.caption("Label mapping is auto-applied in R&D comparisons (0-5 -> fault names).")

    # Baseline quick diagnostics.
    if TARGET_COLUMN in baseline_df.columns:
        base_local = baseline_df.copy()
        if use_mapping:
            base_local[TARGET_COLUMN] = base_local[TARGET_COLUMN].apply(map_label_name)
        base_X, base_y, base_time_cols = prepare_numeric_frame(base_local, TARGET_COLUMN)
        base_dist, _, sep_summary = baseline_label_separation(base_X, base_y)
        top_feats = top_separating_features(base_X, base_y, top_n=15)

        with st.expander("Baseline Diagnostics (Vibration_19param_Default)", expanded=False):
            b1, b2, b3 = st.columns(3)
            b1.metric("Labels in baseline", int(base_y.nunique()))
            avg_dist = float(sep_summary.get("avg_distance", np.nan))
            b2.metric("Average inter-label distance", f"{avg_dist:.2f}" if pd.notna(avg_dist) else "NA")
            cp = sep_summary.get("closest_pair")
            b3.metric("Closest pair", f"{cp[0]} vs {cp[1]}" if cp else "NA")
            if base_time_cols:
                st.caption(f"Ignored time/date columns in baseline: {base_time_cols}")
            if not base_dist.empty:
                base_match_score = (100.0 / (1.0 + base_dist)).clip(0.0, 100.0)
                base_fig = px.imshow(
                    base_match_score,
                    text_auto=".2f",
                    color_continuous_scale="YlOrRd",
                    title="Baseline label-to-label match score [%]",
                )
                st.plotly_chart(base_fig, use_container_width=True)
            if not top_feats.empty:
                st.dataframe(top_feats, use_container_width=True, hide_index=True)

    st.markdown("### New Data Input")
    new_mode = st.radio(
        "Source for new data",
        ["Upload new CSV now", "Use already registered dataset"],
        horizontal=True,
        key="rnd_new_mode",
    )

    non_baseline = [d for d in datasets if d.get("file_path") != baseline_entry.get("file_path")]
    new_df: pd.DataFrame | None = None
    new_name = "new_data"
    selected_registered_path: str | None = None

    if new_mode == "Upload new CSV now":
        rnd_upload = st.file_uploader("Upload new CSV for R&D", type=["csv"], key="rnd_upload_new")
        if rnd_upload is not None:
            new_df = pd.read_csv(rnd_upload)
            new_name = rnd_upload.name
            proposed_name = st.text_input("Name to save this upload (optional)", value="rnd_new_upload")
            if st.button("Save This Uploaded Data to Registry", key="rnd_save_upload"):
                saved = register_dataset(
                    name=proposed_name,
                    source_filename=rnd_upload.name,
                    dataframe=new_df,
                    user_id=user_id,
                )
                st.success(f"Saved: {dataset_label(saved)}")
                write_activity_log(
                    user_id,
                    "dataset",
                    "register_dataset_from_rnd",
                    "Saved uploaded R&D dataset to registry.",
                    target_type="dataset",
                    target_name=str(saved.get("display_name", saved.get("name", proposed_name))),
                    details={
                        "dataset_id": saved.get("dataset_id"),
                        "source_filename": rnd_upload.name,
                        "rows": int(saved.get("rows", 0)),
                        "columns": int(saved.get("columns", 0)),
                    },
                )
    else:
        if not non_baseline:
            st.info("No registered new datasets found. Upload a new CSV.")
        else:
            opts = {dataset_label(d): d for d in non_baseline}
            sel = st.selectbox("Select registered dataset as NEW", list(opts.keys()), key="rnd_new_reg")
            chosen = opts[sel]
            selected_registered_path = chosen["file_path"]
            new_df = load_dataset(chosen["file_path"])
            new_name = dataset_label(chosen)

    if new_df is None:
        st.info("Upload or select new data to run comparison.")
        return

    st.write(f"New data shape: {new_df.shape[0]} rows x {new_df.shape[1]} cols")
    render_rnd_self_diagnostics(
        title="Candidate Self Diagnostics",
        dataset_name=new_name,
        df=new_df,
        use_mapping=use_mapping,
    )

    # Compare new data against fixed baseline.
    summary_a = render_rnd_pairwise(
        title="Comparison A: New vs Fixed Baseline (Vibration_19param_Default)",
        old_name=dataset_label(baseline_entry),
        old_df=baseline_df,
        new_name=new_name,
        new_df=new_df,
        use_mapping=use_mapping,
    )

    # Compare new data against latest prior upload (if available).
    latest_prior = None
    for d in non_baseline:
        if selected_registered_path is not None and d.get("file_path") == selected_registered_path:
            continue
        latest_prior = d
        break

    if latest_prior is not None:
        prior_df = load_dataset(latest_prior["file_path"])
        summary_b = render_rnd_pairwise(
            title="Comparison B: New vs Latest Previous Upload",
            old_name=dataset_label(latest_prior),
            old_df=prior_df,
            new_name=new_name,
            new_df=new_df,
            use_mapping=use_mapping,
        )
        if summary_b:
            st.markdown("### Final R&D Decision Signal")
            st.write(
                {
                    "baseline_comparison_risk": summary_a.get("risk"),
                    "latest_upload_comparison_risk": summary_b.get("risk"),
                }
            )
    else:
        st.info("No previous uploaded dataset found for Comparison B yet.")


def compute_dataset_similarity_score(candidate_df: pd.DataFrame, reference_df: pd.DataFrame) -> dict[str, float | int]:
    cand = candidate_df.copy()
    ref = reference_df.copy()
    cand_num = cand.select_dtypes(include=[np.number]).drop(columns=[TARGET_COLUMN], errors="ignore")
    ref_num = ref.select_dtypes(include=[np.number]).drop(columns=[TARGET_COLUMN], errors="ignore")
    shared = sorted(set(cand_num.columns) & set(ref_num.columns))
    if len(shared) < 5:
        return {
            "similarity_score": np.nan,
            "mean_gap": np.nan,
            "std_gap": np.nan,
            "corr_gap": np.nan,
            "shared_features": int(len(shared)),
        }

    cand_x = cand_num[shared].apply(pd.to_numeric, errors="coerce")
    ref_x = ref_num[shared].apply(pd.to_numeric, errors="coerce")
    cand_x = cand_x.fillna(cand_x.median(numeric_only=True))
    ref_x = ref_x.fillna(ref_x.median(numeric_only=True))
    cand_x = cand_x.fillna(0.0)
    ref_x = ref_x.fillna(0.0)

    ref_mean = ref_x.mean()
    ref_std = ref_x.std(ddof=0).replace(0, 1e-6)
    mean_gap = float(((cand_x.mean() - ref_mean).abs() / ref_std).mean())

    cand_std = cand_x.std(ddof=0).replace(0, 1e-6)
    ref_std_local = ref_x.std(ddof=0).replace(0, 1e-6)
    std_gap = float(np.abs(np.log((cand_std + 1e-6) / (ref_std_local + 1e-6))).mean())

    ref_corr = ref_x.corr().fillna(0.0)
    cand_corr = cand_x.corr().fillna(0.0)
    if len(shared) >= 2:
        tri = np.triu_indices(len(shared), k=1)
        corr_gap = float(np.abs(ref_corr.values[tri] - cand_corr.values[tri]).mean())
    else:
        corr_gap = 0.0

    distance = mean_gap + (0.50 * std_gap) + (0.35 * corr_gap)
    similarity_score = float(100.0 / (1.0 + max(distance, 0.0)))
    return {
        "similarity_score": similarity_score,
        "mean_gap": mean_gap,
        "std_gap": std_gap,
        "corr_gap": corr_gap,
        "shared_features": int(len(shared)),
    }


def cluster_purity_score(cluster_ids: pd.Series, labels: pd.Series) -> float:
    if cluster_ids.empty or labels.empty or len(cluster_ids) != len(labels):
        return np.nan
    ctab = pd.crosstab(cluster_ids.astype(str), labels.astype(str))
    if ctab.empty or ctab.to_numpy().sum() == 0:
        return np.nan
    return float(ctab.max(axis=1).sum() / ctab.to_numpy().sum())


def show_data_analysis_page(user_id: str) -> None:
    st.subheader("Data Analysis Studio")
    st.caption(
        "Detailed data-quality and pattern analysis workspace. This is separate from R&D comparison logic."
    )

    with st.expander("Data Analysis vs R&D Lab (what goes where)", expanded=False):
        st.markdown("**Data Analysis Studio (this page):**")
        st.markdown("- Dataset profile, quality checks, missing/duplicate checks.")
        st.markdown("- Registry matching score against all registered datasets.")
        st.markdown("- Self-structure analysis and K-Means natural grouping quality.")
        st.markdown("- Cluster purity + silhouette diagnostics.")
        st.markdown("**R&D Lab:**")
        st.markdown("- Baseline-vs-new drift analysis and label continuity checks.")
        st.markdown("- Old-vs-new mismatch heatmaps and risk signal for deployment decisions.")

    source_mode = st.radio(
        "Input source",
        ["Upload CSV/TXT", "Use registered dataset"],
        horizontal=True,
        key="data_analysis_source_mode",
    )

    input_df: pd.DataFrame | None = None
    input_name = "input_data"
    selected_registered_path: str | None = None
    if source_mode == "Upload CSV/TXT":
        upload = st.file_uploader("Upload data for analysis", type=["csv", "txt"], key="data_analysis_upload")
        txt_label_choice = None
        if upload is not None and Path(str(upload.name)).suffix.lower() == ".txt":
            txt_label_choice = st.selectbox(
                "TXT label (optional)",
                ["none"] + SUPER_LABEL_SEQUENCE,
                index=0,
                key="data_analysis_txt_label",
            )
        if upload is not None:
            try:
                input_df, input_name = parse_csv_or_txt_upload(
                    upload,
                    txt_label=None if txt_label_choice in {None, "none"} else txt_label_choice,
                )
                input_df, _ = apply_optional_time_window_selector(
                    input_df,
                    key_prefix="data_analysis_input_upload",
                    label_text="Select particular time window for analysis input",
                )
            except Exception as exc:
                st.error(f"Failed to parse input: {exc}")
    else:
        datasets = list_datasets(user_id)
        if not datasets:
            st.info("No registered dataset available.")
        else:
            ds_opts = {dataset_label(d): d for d in datasets}
            selected_ds = st.selectbox(
                "Select registered dataset",
                list(ds_opts.keys()),
                key="data_analysis_dataset_select",
            )
            ds_entry = ds_opts[selected_ds]
            selected_registered_path = str(ds_entry.get("file_path", ""))
            input_df = load_dataset(ds_entry["file_path"])
            input_name = str(ds_entry.get("display_name", ds_entry.get("name", "dataset")))
            input_df, _ = apply_optional_time_window_selector(
                input_df,
                key_prefix="data_analysis_input_registered",
                label_text="Select particular time window for analysis input",
            )

    if input_df is None:
        st.info("Upload or select data to begin analysis.")
        return
    if input_df.empty:
        st.warning("No rows available after filtering.")
        return

    st.markdown("### Data Profile")
    d1, d2, d3, d4 = st.columns(4)
    rows = int(len(input_df))
    cols = int(input_df.shape[1])
    missing_pct = float((input_df.isna().sum().sum() / max(rows * max(cols, 1), 1)) * 100.0)
    duplicate_rows = int(input_df.duplicated().sum())
    d1.metric("Rows", f"{rows:,}")
    d2.metric("Columns", f"{cols:,}")
    d3.metric("Missing Cells", f"{missing_pct:.2f}%")
    d4.metric("Duplicate Rows", f"{duplicate_rows:,}")
    st.caption(f"Input dataset: `{input_name}` | shape: {rows} x {cols}")

    preview_cols = st.columns([1.5, 1.5])
    with preview_cols[0]:
        st.markdown("#### Head Preview")
        st.dataframe(input_df.head(40), use_container_width=True, hide_index=True)
    with preview_cols[1]:
        st.markdown("#### Numeric Summary")
        num_summary = input_df.select_dtypes(include=[np.number]).describe().T.reset_index().rename(columns={"index": "feature"})
        st.dataframe(num_summary.head(50), use_container_width=True, hide_index=True)

    if TARGET_COLUMN in input_df.columns:
        label_series = input_df[TARGET_COLUMN].apply(map_label_name).astype(str)
        label_dist = label_series.value_counts().rename_axis("label").reset_index(name="rows")
        fig_label = px.bar(label_dist, x="label", y="rows", color="label", title="Label Distribution (Input)")
        fig_label.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig_label, use_container_width=True)
    else:
        label_series = pd.Series(dtype=str)
        st.info(f"`{TARGET_COLUMN}` column not found. Label-driven diagnostics will be limited.")

    st.markdown("### Registered Dataset Match Check")
    datasets = list_datasets(user_id)
    match_rows: list[dict[str, float | int | str]] = []
    for ds in datasets:
        ds_path = str(ds.get("file_path", ""))
        if selected_registered_path and ds_path == selected_registered_path:
            continue
        try:
            ref_df = load_dataset(ds_path)
            sim = compute_dataset_similarity_score(input_df, ref_df)
            if TARGET_COLUMN in input_df.columns and TARGET_COLUMN in ref_df.columns:
                cand_labels = set(input_df[TARGET_COLUMN].apply(map_label_name).astype(str).unique().tolist())
                ref_labels = set(ref_df[TARGET_COLUMN].apply(map_label_name).astype(str).unique().tolist())
                overlap = float((len(cand_labels & ref_labels) / max(len(cand_labels), 1)) * 100.0)
            else:
                overlap = np.nan
            match_rows.append(
                {
                    "dataset_label": dataset_label(ds),
                    "dataset_name": str(ds.get("display_name", ds.get("name", "dataset"))),
                    "similarity_score": float(sim["similarity_score"]) if pd.notna(sim["similarity_score"]) else np.nan,
                    "shared_features": int(sim["shared_features"]),
                    "mean_gap": float(sim["mean_gap"]) if pd.notna(sim["mean_gap"]) else np.nan,
                    "std_gap": float(sim["std_gap"]) if pd.notna(sim["std_gap"]) else np.nan,
                    "corr_gap": float(sim["corr_gap"]) if pd.notna(sim["corr_gap"]) else np.nan,
                    "label_overlap_pct": overlap,
                }
            )
        except Exception:
            continue

    if not match_rows:
        st.info("No registered datasets available for matching.")
        best_match_df = pd.DataFrame()
    else:
        match_df = pd.DataFrame(match_rows).sort_values(by="similarity_score", ascending=False, na_position="last")
        st.dataframe(match_df, use_container_width=True, hide_index=True)
        best_match_df = match_df.head(1)
        if not best_match_df.empty and pd.notna(best_match_df.iloc[0]["similarity_score"]):
            best_score = float(best_match_df.iloc[0]["similarity_score"])
            best_name = str(best_match_df.iloc[0]["dataset_name"])
            if best_score >= 70.0:
                st.success(f"Best match found: `{best_name}` with similarity score {best_score:.2f}.")
            else:
                st.warning(f"Best similarity is {best_score:.2f} (`{best_name}`), so this data looks shifted.")
        else:
            st.warning("Could not compute similarity scores due insufficient shared numeric features.")

    st.markdown("### Self Data Structure Analysis")
    render_rnd_self_diagnostics(
        title="Self Diagnostics (Input Data)",
        dataset_name=input_name,
        df=input_df,
        use_mapping=True,
    )

    if not best_match_df.empty and pd.notna(best_match_df.iloc[0]["similarity_score"]) and float(best_match_df.iloc[0]["similarity_score"]) >= 70.0:
        best_dataset_label = str(best_match_df.iloc[0]["dataset_label"])
        ref_entry = next((d for d in datasets if dataset_label(d) == best_dataset_label), None)
        if ref_entry is not None:
            try:
                ref_df = load_dataset(ref_entry["file_path"])
                st.markdown("### Advanced Match Diagnostics (Input vs Best Matched Registered Dataset)")
                ref_local = ref_df.copy()
                new_local = input_df.copy()
                if TARGET_COLUMN in ref_local.columns:
                    ref_local[TARGET_COLUMN] = ref_local[TARGET_COLUMN].apply(map_label_name)
                if TARGET_COLUMN in new_local.columns:
                    new_local[TARGET_COLUMN] = new_local[TARGET_COLUMN].apply(map_label_name)
                ref_X, _, _ = prepare_numeric_frame(ref_local, TARGET_COLUMN)
                new_X, _, _ = prepare_numeric_frame(new_local, TARGET_COLUMN)
                drift_df, drift_summary = old_vs_new_drift(ref_X, new_X)
                if not drift_df.empty:
                    top_drift = drift_df.head(20).copy()
                    st.dataframe(top_drift, use_container_width=True, hide_index=True)
                    fig_drift = px.bar(
                        top_drift,
                        x="feature",
                        y="abs_mean_shift",
                        title="Top Feature Mean Shift (z-scale) vs Best Match",
                    )
                    fig_drift.update_layout(height=340, xaxis_tickangle=-35)
                    st.plotly_chart(fig_drift, use_container_width=True)
                st.caption(
                    f"Drift summary: avg_shift={float(drift_summary.get('avg_shift', np.nan)):.2f}, "
                    f"high_drift_count={int(drift_summary.get('high_drift_count', 0))}."
                )
            except Exception as exc:
                st.warning(f"Advanced match diagnostics skipped: {exc}")

    st.markdown("### K-Means Cluster Analysis (for data understanding, not model training)")
    st.caption(
        "K-Means groups similar rows by feature patterns without labels. "
        "Then cluster-label alignment is checked to measure separation quality."
    )
    st.markdown(
        "Evaluation metrics used: **silhouette score** (cluster compactness/separation) and "
        "**cluster purity** (how concentrated each cluster is to one label)."
    )

    km_numeric = input_df.select_dtypes(include=[np.number]).drop(columns=[TARGET_COLUMN], errors="ignore")
    km_numeric = km_numeric.dropna(axis=1, how="all")
    if km_numeric.empty:
        st.warning("K-Means skipped: no numeric features available.")
        return

    km_numeric = km_numeric.apply(pd.to_numeric, errors="coerce")
    km_numeric = km_numeric.fillna(km_numeric.median(numeric_only=True)).fillna(0.0)
    max_rows = st.slider("Max rows used for K-Means (for speed)", 1000, 30000, 8000, 500, key="da_kmeans_max_rows")
    km_input = km_numeric.copy()
    km_label_input = input_df[TARGET_COLUMN].apply(map_label_name).astype(str) if TARGET_COLUMN in input_df.columns else pd.Series(dtype=str)
    if len(km_input) > max_rows:
        sample_idx = km_input.sample(n=max_rows, random_state=42).index
        km_input = km_input.loc[sample_idx].reset_index(drop=True)
        if not km_label_input.empty:
            km_label_input = km_label_input.loc[sample_idx].reset_index(drop=True)
        st.caption(f"K-Means uses sampled rows: {len(km_input):,} / {len(km_numeric):,}")
    else:
        km_input = km_input.reset_index(drop=True)
        if not km_label_input.empty:
            km_label_input = km_label_input.reset_index(drop=True)

    if len(km_input) < 3:
        st.warning("K-Means skipped: at least 3 rows are required after preprocessing.")
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(km_input)
    max_k = max(2, min(15, len(km_input) - 1))
    if max_k < 2:
        st.warning("K-Means skipped: insufficient rows for clustering.")
        return

    search_upper_default = min(10, max_k)
    search_upper_min = 2 if max_k <= 2 else 3
    search_upper = st.slider(
        "Auto-search K upper bound",
        min_value=search_upper_min,
        max_value=max_k,
        value=search_upper_default,
        step=1,
        key="da_kmeans_search_upper",
    )
    candidate_ks = list(range(2, int(search_upper) + 1))

    candidate_rows: list[dict[str, float | int]] = []
    for k in candidate_ks:
        try:
            km_tmp = KMeans(n_clusters=int(k), n_init=20, random_state=42)
            tmp_ids = km_tmp.fit_predict(X_scaled)
            if len(set(tmp_ids)) > 1:
                sil = float(silhouette_score(X_scaled, tmp_ids))
            else:
                sil = np.nan
            candidate_rows.append(
                {
                    "k": int(k),
                    "silhouette_score": sil,
                    "inertia": float(km_tmp.inertia_),
                }
            )
        except Exception:
            candidate_rows.append(
                {
                    "k": int(k),
                    "silhouette_score": np.nan,
                    "inertia": np.nan,
                }
            )

    candidate_df = pd.DataFrame(candidate_rows)
    valid_candidate_df = candidate_df.dropna(subset=["silhouette_score"]).copy()
    if valid_candidate_df.empty:
        auto_k = min(max_k, max(2, int(km_label_input.nunique()) if not km_label_input.empty else 4))
        auto_sil = np.nan
    else:
        best_row = valid_candidate_df.sort_values(by="silhouette_score", ascending=False).iloc[0]
        auto_k = int(best_row["k"])
        auto_sil = float(best_row["silhouette_score"])

    manual_override = st.checkbox("Manual K override", value=False, key="da_kmeans_manual_override")
    if manual_override:
        k_clusters = st.slider(
            "Manual number of clusters (K)",
            min_value=2,
            max_value=max_k,
            value=auto_k,
            step=1,
            key="da_kmeans_manual_k",
        )
    else:
        k_clusters = int(auto_k)
        st.info(
            f"Auto-selected cluster count based on best silhouette: **K = {k_clusters}**"
            + (f" (silhouette {auto_sil:.2f})" if pd.notna(auto_sil) else "")
        )

    if not candidate_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### K Search Table")
            st.dataframe(candidate_df.sort_values(by="k"), use_container_width=True, hide_index=True)
        with c2:
            fig_search = px.line(
                candidate_df.sort_values(by="k"),
                x="k",
                y="silhouette_score",
                markers=True,
                title="Silhouette Score by K (auto search)",
            )
            fig_search.update_layout(height=320)
            st.plotly_chart(fig_search, use_container_width=True)

    kmeans = KMeans(n_clusters=int(k_clusters), n_init=20, random_state=42)
    cluster_ids = pd.Series(kmeans.fit_predict(X_scaled), name="cluster")
    if len(cluster_ids.unique()) > 1:
        try:
            silhouette = float(silhouette_score(X_scaled, cluster_ids))
        except Exception:
            silhouette = np.nan
    else:
        silhouette = np.nan
    purity = cluster_purity_score(cluster_ids, km_label_input) if not km_label_input.empty else np.nan

    km1, km2, km3, km4 = st.columns(4)
    km1.metric("Rows used", f"{len(cluster_ids):,}")
    km2.metric("Selected K", f"{int(k_clusters)}")
    km3.metric("Silhouette Score", "NA" if pd.isna(silhouette) else f"{silhouette:.2f}")
    km4.metric("Cluster Purity", "NA" if pd.isna(purity) else f"{purity:.2f}")

    cluster_size = cluster_ids.value_counts().sort_index().rename_axis("cluster").reset_index(name="rows")
    fig_cluster_size = px.bar(cluster_size, x="cluster", y="rows", color="cluster", title="Cluster Size Distribution")
    fig_cluster_size.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_cluster_size, use_container_width=True)

    if not km_label_input.empty:
        ctab_counts = pd.crosstab(cluster_ids, km_label_input)
        ctab_cluster_pct = (ctab_counts.div(ctab_counts.sum(axis=1), axis=0) * 100.0).fillna(0.0)
        ctab_fault_pct = (ctab_counts.T.div(ctab_counts.T.sum(axis=1), axis=0) * 100.0).fillna(0.0)

        fig_ctab = px.imshow(
            ctab_cluster_pct,
            text_auto=".2f",
            color_continuous_scale="YlGnBu",
            title="Cluster Composition by Fault (%)",
        )
        fig_ctab.update_layout(height=420)
        st.plotly_chart(fig_ctab, use_container_width=True)

        st.markdown("#### Cluster-Level Fault Profile")
        cluster_profile_rows: list[dict[str, float | int | str]] = []
        for cluster_id in sorted(ctab_counts.index.tolist()):
            row = ctab_counts.loc[cluster_id]
            total = int(row.sum())
            if total <= 0:
                continue
            row_pct = (row / max(total, 1)) * 100.0
            dominant_fault = str(row.idxmax())
            dominant_pct = float(row_pct.max())
            mixed_faults = int((row_pct >= 10.0).sum())
            top3 = row_pct.sort_values(ascending=False).head(3)
            top3_text = ", ".join([f"{idx} ({val:.2f}%)" for idx, val in top3.items()])
            if dominant_pct >= 85 and mixed_faults <= 1:
                quality = "distinct_cluster"
            elif dominant_pct >= 60:
                quality = "partially_mixed"
            else:
                quality = "highly_mixed"
            cluster_profile_rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "rows": total,
                    "dominant_fault": dominant_fault,
                    "dominant_fault_pct_in_cluster": round(dominant_pct, 2),
                    "faults_ge_10pct_in_cluster": mixed_faults,
                    "top_fault_mix": top3_text,
                    "cluster_quality": quality,
                }
            )
        cluster_profile_df = pd.DataFrame(cluster_profile_rows)
        st.dataframe(cluster_profile_df, use_container_width=True, hide_index=True)

        st.markdown("#### Fault-to-Cluster Spread (how each fault is distributed)")
        fault_behavior_rows: list[dict[str, float | int | str]] = []
        for fault_name in sorted(ctab_fault_pct.index.tolist()):
            spread = ctab_fault_pct.loc[fault_name].sort_values(ascending=False)
            total_rows_fault = int(ctab_counts[fault_name].sum()) if fault_name in ctab_counts.columns else 0
            if total_rows_fault <= 0:
                continue
            dominant_cluster = int(spread.index[0])
            dominant_cluster_pct = float(spread.iloc[0])
            clusters_ge_10pct = int((spread >= 10.0).sum())
            clusters_ge_5pct = int((spread >= 5.0).sum())
            second_pct = float(spread.iloc[1]) if len(spread) > 1 else 0.0
            split_gap_pct = dominant_cluster_pct - second_pct

            dom_cluster_counts = ctab_counts.loc[dominant_cluster].copy()
            dom_cluster_total = max(int(dom_cluster_counts.sum()), 1)
            dom_cluster_pct = (dom_cluster_counts / dom_cluster_total) * 100.0
            other_fault_pct = dom_cluster_pct.drop(labels=[fault_name], errors="ignore")
            if other_fault_pct.empty:
                top_other_fault = "none"
                top_other_pct = 0.0
            else:
                top_other_fault = str(other_fault_pct.sort_values(ascending=False).index[0])
                top_other_pct = float(other_fault_pct.sort_values(ascending=False).iloc[0])

            if dominant_cluster_pct >= 80 and clusters_ge_10pct == 1:
                pattern = "distinct_fault_signature"
            elif dominant_cluster_pct >= 55:
                pattern = "partially_split_signature"
            else:
                pattern = "highly_split_or_overlapping"

            fault_behavior_rows.append(
                {
                    "fault": fault_name,
                    "rows_for_fault": total_rows_fault,
                    "dominant_cluster": dominant_cluster,
                    "fault_pct_in_dominant_cluster": round(dominant_cluster_pct, 2),
                    "fault_spread_clusters_ge_10pct": clusters_ge_10pct,
                    "fault_spread_clusters_ge_5pct": clusters_ge_5pct,
                    "dominance_gap_pct_vs_2nd_cluster": round(split_gap_pct, 2),
                    "top_other_fault_in_dominant_cluster": top_other_fault,
                    "top_other_fault_pct_in_dominant_cluster": round(top_other_pct, 2),
                    "fault_cluster_pattern": pattern,
                }
            )
        fault_behavior_df = pd.DataFrame(fault_behavior_rows)
        st.dataframe(fault_behavior_df, use_container_width=True, hide_index=True)
        st.caption(
            "Interpretation: higher `fault_pct_in_dominant_cluster` and low spread means a cleaner fault signature. "
            "High spread or high other-fault overlap means the fault pattern is mixed/ambiguous."
        )
    else:
        st.info(
            f"`{TARGET_COLUMN}` is not present, so fault-vs-cluster diagnostics cannot be computed. "
            "Add labels in input data to get detailed fault-cluster tables."
        )

    cluster_pca_df = pca_projection(km_input, cluster_ids.astype(str).map(lambda x: f"C{x}"))
    if not cluster_pca_df.empty:
        fig_pca_cluster = px.scatter(
            cluster_pca_df,
            x="pc1",
            y="pc2",
            color="label",
            opacity=0.65,
            title="K-Means Cluster Projection (PCA 2D)",
        )
        st.plotly_chart(fig_pca_cluster, use_container_width=True)


def show_home_page(current_user: str, datasets_count: int, artifacts_count: int) -> None:
    st.markdown(
        """
        <style>
        .home-hero {
            padding: 22px 24px;
            border-radius: 14px;
            border: 1px solid #bfdbfe;
            background: linear-gradient(135deg, #eff6ff 0%, #eef2ff 55%, #f8fafc 100%);
            box-shadow: 0 10px 26px rgba(30, 64, 175, 0.12);
            margin-bottom: 16px;
        }
        .home-brand {
            font-size: 34px;
            font-weight: 800;
            line-height: 1.15;
            color: #1e3a8a;
            margin: 0;
        }
        .home-title {
            font-size: 22px;
            font-weight: 700;
            color: #0f172a;
            margin: 6px 0 8px 0;
        }
        .home-sub {
            font-size: 14px;
            color: #334155;
            margin: 0;
        }
        .home-card {
            border: 1px solid #dbeafe;
            border-radius: 12px;
            background: #ffffff;
            padding: 14px 14px 12px 14px;
            box-shadow: 0 8px 18px rgba(15, 23, 42, 0.06);
            height: 100%;
        }
        .home-card h4 {
            margin: 0 0 6px 0;
            color: #1e3a8a;
            font-size: 16px;
            font-weight: 700;
        }
        .home-card p {
            margin: 0;
            color: #334155;
            font-size: 13px;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="home-hero">
            <p class="home-brand">Xylem - Let's Solve Water Together</p>
            <p class="home-title">Pump Vibration AI Studio</p>
            <p class="home-sub">
                End-to-end local platform for vibration data conversion, detailed data analysis, R&D pattern analysis,
                multi-model training, operations diagnostics, and inference.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Current User", current_user)
    m2.metric("Registered Datasets", datasets_count)
    m3.metric("Saved Models", artifacts_count)

    st.markdown("### What This Application Can Do")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        """
        <div class="home-card">
            <h4>1) Data Ingestion</h4>
            <p>Convert TXT logs to structured 19-parameter CSV, select time windows, assign labels, merge files, and register datasets.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c2.markdown(
        """
        <div class="home-card">
            <h4>2) Data Analysis + R&D</h4>
            <p>Run detailed data profiling, registry matching, clustering quality checks, and baseline/new drift risk analysis before training.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c3.markdown(
        """
        <div class="home-card">
            <h4>3) Model Training</h4>
            <p>Train supervised, neural, and unsupervised models with quality checks, CV controls, reports, and artifact versioning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c4.markdown(
        """
        <div class="home-card">
            <h4>4) Operations & Inference</h4>
            <p>Run single/fleet diagnostics, monitor fault trends, perform inference on new batches, and export bundles and reports.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Recommended Flow")
    st.info(
        "Start from Home -> Data Registry / TXT Converter -> Data Analysis -> R&D Lab -> Training Lab or Super Training -> Model Registry -> Import Model (optional) -> Operations Dashboard -> Inference -> Reports & Downloads -> Logs -> Help."
    )


st.set_page_config(page_title="Pump Vibration AI Studio", layout="wide")
apply_theme()
st.title("Pump Vibration AI Studio")
st.caption("All-in-one local software for training, testing, reporting, and deployment assets.")

if "auth_user" not in st.session_state:
    st.session_state.auth_user = None

if st.session_state.auth_user is None:
    login_tab, signup_tab, reset_tab, help_tab = st.tabs(
        ["Login", "Sign Up", "Forgot Password", "Getting Trouble?"]
    )

    with login_tab:
        with st.form("login_form"):
            login_id = st.text_input("Login ID")
            password = st.text_input("Password", type="password")
            login_submit = st.form_submit_button("Login")
        if login_submit:
            ok, user, msg = authenticate_user(login_id, password)
            if ok:
                st.session_state.auth_user = user
                st.session_state.auth_login_at = datetime.now().isoformat(timespec="seconds")
                st.session_state.auth_session_id = (
                    f"{user['login_id']}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                ensure_user_directories(user["login_id"])
                write_activity_log(
                    user["login_id"],
                    "auth",
                    "login",
                    "User logged in successfully.",
                    target_type="account",
                    target_name=user["login_id"],
                    details={"name": user.get("name"), "login_at": st.session_state.auth_login_at},
                )
                st.success("Login successful.")
                st.rerun()
            else:
                st.error(msg)

    with signup_tab:
        with st.form("signup_form"):
            access_code = st.text_input("Signup Access Code", type="password")
            name = st.text_input("Name")
            new_login = st.text_input("Choose Login ID")
            new_password = st.text_input("Choose Password", type="password")
            signup_submit = st.form_submit_button("Create Account")
        if signup_submit:
            ok, msg = signup_user(name=name, login_id=new_login, password=new_password, access_code=access_code)
            if ok:
                write_activity_log(
                    new_login,
                    "auth",
                    "signup",
                    "New account created.",
                    target_type="account",
                    target_name=new_login,
                    details={"name": name},
                )
                st.success("Account created. You can login now.")
            else:
                st.error(msg)

    with reset_tab:
        with st.form("reset_form"):
            reset_login = st.text_input("Login ID for reset")
            reset_code = st.text_input("Reset Access Code", type="password")
            new_pass = st.text_input("New Password", type="password")
            reset_submit = st.form_submit_button("Update Password")
        if reset_submit:
            ok, msg = reset_password(reset_login, reset_code, new_pass)
            if ok:
                write_activity_log(
                    reset_login,
                    "auth",
                    "reset_password",
                    "Password updated successfully.",
                    target_type="account",
                    target_name=reset_login,
                )
                st.success(msg)
            else:
                st.error(msg)

    with help_tab:
        st.subheader("Need Help?")
        st.info("For any account access issue, contact Jiten Advani on Microsoft Teams.")
        st.markdown(
            """
            - If you are getting problem in login: contact Jiten Advani on Teams.
            - If you forgot password: contact Jiten Advani on Teams.
            - If you want to create new account / sign up: contact Jiten Advani on Teams.
            - If you forgot your Login ID: contact Jiten Advani on Teams.
            """
        )
        st.markdown("##### Quick Checks Before Contacting")
        st.markdown(
            """
            - Ensure Login ID has no extra spaces.
            - Check Caps Lock before entering password.
            - Use the correct access code on Sign Up / Forgot Password tabs.
            - Retry once after closing and reopening the app.
            """
        )
    st.stop()

current_user = st.session_state.auth_user["login_id"]
ensure_user_directories(current_user)
if "auth_login_at" not in st.session_state:
    st.session_state.auth_login_at = datetime.now().isoformat(timespec="seconds")
if "auth_session_id" not in st.session_state:
    st.session_state.auth_session_id = f"{current_user}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

groups = build_model_groups()
available_supervised = list(groups.get("supervised", {}).keys())
available_neural = list(groups.get("neural_network", {}).keys())
available_unsupervised = list_supported_unsupervised_models()
tensorflow_available = "tensorflow_dense" in available_neural

datasets_count = len(list_datasets(current_user))
artifacts_count = len(list_artifacts(current_user))
login_time = str(st.session_state.get("auth_login_at", ""))[:19]

st.markdown(
    """
    <style>
    .main .block-container {
        padding-bottom: 110px !important;
    }
    .st-key-profile_btn button {
        position: fixed !important;
        top: 60px !important;
        right: 14px !important;
        z-index: 1200 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 46px !important;
        min-width: 46px !important;
        height: 46px !important;
        min-height: 46px !important;
        border-radius: 999px !important;
        border: 1px solid #1d4ed8 !important;
        background: #1e40af !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        padding: 0 !important;
        box-shadow: 0 8px 20px rgba(30, 64, 175, 0.35);
    }
    .st-key-profile_btn button:hover {
        border-color: #1e3a8a !important;
        background: #1d4ed8 !important;
        box-shadow: 0 10px 24px rgba(30, 64, 175, 0.45);
    }
    .st-key-profile_btn button p {
        font-size: 1.25rem !important;
        line-height: 1 !important;
        margin: 0 !important;
        color: #ffffff !important;
    }
    .profile-panel-fixed {
        position: fixed;
        top: 114px;
        right: 14px;
        z-index: 1199;
        width: 280px;
        padding: 12px 14px;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        background: #ffffff;
        color: #0f172a;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .profile-panel-fixed .profile-title {
        font-size: 14px;
        font-weight: 700;
        margin-bottom: 10px;
        color: #1e3a8a;
    }
    .profile-panel-fixed .profile-row {
        display: flex;
        justify-content: space-between;
        gap: 10px;
        padding: 6px 0;
        border-bottom: 1px solid #e5e7eb;
        font-size: 13px;
    }
    .profile-panel-fixed .profile-row:last-child {
        border-bottom: none;
    }
    .profile-panel-fixed .k {
        color: #475569;
        font-weight: 600;
    }
    .profile-panel-fixed .v {
        color: #0f172a;
        font-weight: 700;
        text-align: right;
    }
    .st-key-profile_close_btn button {
        position: fixed !important;
        top: 122px !important;
        right: 22px !important;
        z-index: 1201 !important;
        width: 28px !important;
        min-width: 28px !important;
        height: 28px !important;
        min-height: 28px !important;
        border-radius: 999px !important;
        border: 1px solid #cbd5e1 !important;
        background: #f8fafc !important;
        color: #334155 !important;
        padding: 0 !important;
    }
    .st-key-top_logout_btn button {
        position: fixed !important;
        top: 264px !important;
        right: 28px !important;
        z-index: 1201 !important;
        width: 252px !important;
        border-radius: 8px !important;
        background: #dc2626 !important;
        border: 1px solid #b91c1c !important;
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    .st-key-top_logout_btn button:hover {
        background: #b91c1c !important;
        border-color: #991b1b !important;
    }
    .app-static-footer {
        position: fixed;
        left: 0;
        right: 0;
        bottom: 0;
        z-index: 900;
        padding: 12px 14px;
        border-top: 1px solid #cbd5e1;
        background: #f8fafc;
        color: #0f172a;
        font-size: 12px;
    }
    .app-static-footer .footer-row {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
    }
    .app-static-footer .footer-note {
        color: #94a3b8;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

avatar_label = (str(current_user).strip()[:1] or "U").upper()
if "profile_menu_open" not in st.session_state:
    st.session_state.profile_menu_open = False
if "alert_mode_enabled" not in st.session_state:
    st.session_state.alert_mode_enabled = True
if "alert_visual_enabled" not in st.session_state:
    st.session_state.alert_visual_enabled = True
if "alert_sound_enabled" not in st.session_state:
    st.session_state.alert_sound_enabled = True

# Render avatar trigger (fixed by CSS)
profile_clicked = st.button(avatar_label, key="profile_btn")
if profile_clicked:
    st.session_state.profile_menu_open = not st.session_state.profile_menu_open

if st.session_state.profile_menu_open:
    st.markdown(
        f"""
        <div class="profile-panel-fixed">
            <div class="profile-title">Profile</div>
            <div class="profile-row"><span class="k">User</span><span class="v">{current_user}</span></div>
            <div class="profile-row"><span class="k">Login Time</span><span class="v">{login_time}</span></div>
            <div class="profile-row"><span class="k">Datasets</span><span class="v">{datasets_count}</span></div>
            <div class="profile-row"><span class="k">Models</span><span class="v">{artifacts_count}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("x", key="profile_close_btn"):
        st.session_state.profile_menu_open = False
        st.rerun()
    if st.button("Logout", key="top_logout_btn"):
        write_activity_log(
            current_user,
            "auth",
            "logout",
            "User logged out.",
            target_type="account",
            target_name=current_user,
        )
        st.session_state.auth_user = None
        st.session_state.pop("auth_login_at", None)
        st.session_state.pop("auth_session_id", None)
        st.session_state.profile_menu_open = False
        st.session_state.logs_access_granted = False
        st.session_state.logs_access_granted_for = ""
        st.session_state.pop("logs_access_verified_at", None)
        st.rerun()

section_options = [
    "Home",
    "TXT Converter",
    "Data Registry",
    "Data Analysis",
    "R&D Lab",
    "Training Lab",
    "Super Training",
    "Model Registry",
    "Import Model",
    "Operations Dashboard",
    "Multi-Model Compare",
    "Inference",
    "Reports & Downloads",
    "Logs",
    "Help",
]
if "main_section_nav" not in st.session_state:
    st.session_state.main_section_nav = "Home"
active_section = st.radio(
    "Section",
    section_options,
    horizontal=True,
    index=0,
    key="main_section_nav",
)

if active_section == "Home":
    show_home_page(current_user, datasets_count, artifacts_count)

if active_section == "TXT Converter":
    show_txt_converter(current_user)

if active_section == "Data Registry":
    st.subheader("Register Dataset")
    uploaded = st.file_uploader("Upload pump vibration CSV", type=["csv"], key="data_upload")
    dataset_name = st.text_input("Dataset name", value="pump_vibration_batch")
    auto_train_after_register = st.checkbox("Auto-train all sections after register", value=False)
    auto_test_size = st.slider("Auto-train test ratio", 0.1, 0.4, 0.2, 0.05, key="auto_test")

    if uploaded is not None:
        preview_df = pd.read_csv(uploaded)
        preview_df, _ = apply_optional_time_window_selector(
            preview_df,
            key_prefix="data_registry_upload",
            label_text="Select particular time window before register",
        )
        st.write("Preview", preview_df.head())
        st.write(f"Shape: {preview_df.shape[0]} rows x {preview_df.shape[1]} columns")
        if preview_df.empty:
            st.warning("No rows left after time filtering. Adjust time range before registering.")

        if st.button("Register dataset", type="primary"):
            if preview_df.empty:
                st.error("Cannot register empty dataset. Adjust time range and retry.")
                st.stop()
            entry = register_dataset(dataset_name, uploaded.name, preview_df, user_id=current_user)
            st.success(f"Registered: {entry['name']} ({entry['rows']} rows)")
            write_activity_log(
                current_user,
                "dataset",
                "register_dataset",
                "Registered a new dataset.",
                target_type="dataset",
                target_name=str(entry.get("display_name", entry.get("name", dataset_name))),
                details={
                    "dataset_id": entry.get("dataset_id"),
                    "source_filename": uploaded.name,
                    "rows": int(entry.get("rows", 0)),
                    "columns": int(entry.get("columns", 0)),
                    "auto_train_selected": bool(auto_train_after_register),
                },
            )

            if auto_train_after_register:
                if TARGET_COLUMN not in preview_df.columns:
                    st.error(f"Auto-train skipped: required target '{TARGET_COLUMN}' missing.")
                    write_activity_log(
                        current_user,
                        "training",
                        "auto_train_after_register",
                        "Auto-train skipped because target column was missing.",
                        status="error",
                        target_type="dataset",
                        target_name=str(entry.get("display_name", entry.get("name", dataset_name))),
                        details={"required_target": TARGET_COLUMN, "source_filename": uploaded.name},
                    )
                else:
                    auto_df = prepare_train_df(preview_df, use_mapping=True)
                    labels = sorted(auto_df[TARGET_COLUMN].dropna().astype(str).unique().tolist())
                    normal_label = "Normal_Mode" if "Normal_Mode" in labels else labels[0]
                    validation = validate_training_dataframe(auto_df, TARGET_COLUMN)
                    if validation.is_valid:
                        try:
                            auto_supervised_models = list(available_supervised)
                            auto_neural_models = list(available_neural)
                            auto_unsupervised_models = list(available_unsupervised)
                            write_activity_log(
                                current_user,
                                "training",
                                "auto_train_after_register",
                                "Started automatic training after dataset registration.",
                                target_type="dataset",
                                target_name=str(entry.get("display_name", entry.get("name", dataset_name))),
                                details={
                                    "dataset_id": entry.get("dataset_id"),
                                    "supervised_models": auto_supervised_models,
                                    "neural_models": auto_neural_models,
                                    "unsupervised_models": auto_unsupervised_models,
                                },
                            )
                            auto_total_steps = (
                                (len(auto_supervised_models) * (1 + DEFAULT_CV_FOLDS))
                                + (len(auto_neural_models) * (1 + DEFAULT_CV_FOLDS))
                                + len(auto_unsupervised_models)
                            )
                            auto_total_steps = max(auto_total_steps, 1)
                            auto_progress = st.progress(0)
                            auto_status = st.empty()
                            auto_counter = {"value": 0}
                            auto_start = datetime.now()

                            def on_auto_progress(message: str) -> None:
                                auto_counter["value"] += 1
                                current = min(auto_counter["value"], auto_total_steps)
                                auto_progress.progress(current / auto_total_steps)
                                elapsed = (datetime.now() - auto_start).total_seconds()
                                eta_sec = (elapsed / current) * (auto_total_steps - current) if current > 0 else 0.0
                                auto_status.info(
                                    f"Auto-train {current}/{auto_total_steps}: {message} "
                                    f"| Elapsed {elapsed:.0f}s | ETA {eta_sec:.0f}s"
                                )

                            with st.spinner("Running full auto-train..."):
                                results: dict[str, pd.DataFrame] = {}
                                if auto_supervised_models:
                                    results["Supervised Models"] = run_scenario(
                                        auto_df,
                                        current_user,
                                        entry.get("display_name", entry["name"]),
                                        entry.get("dataset_id"),
                                        "supervised_multiclass",
                                        normal_label,
                                        auto_supervised_models,
                                        auto_test_size,
                                        run_cross_validation=True,
                                        cv_folds=DEFAULT_CV_FOLDS,
                                        tf_epochs=DEFAULT_TF_EPOCHS,
                                        tf_batch_size=DEFAULT_TF_BATCH_SIZE,
                                        progress_callback=on_auto_progress,
                                    )
                                if auto_neural_models:
                                    results["Neural Network Models"] = run_scenario(
                                        auto_df,
                                        current_user,
                                        entry.get("display_name", entry["name"]),
                                        entry.get("dataset_id"),
                                        "neural_multiclass",
                                        normal_label,
                                        auto_neural_models,
                                        auto_test_size,
                                        run_cross_validation=True,
                                        cv_folds=DEFAULT_CV_FOLDS,
                                        tf_epochs=DEFAULT_TF_EPOCHS,
                                        tf_batch_size=DEFAULT_TF_BATCH_SIZE,
                                        progress_callback=on_auto_progress,
                                    )
                                for unsup_model in auto_unsupervised_models:
                                    results[f"Unsupervised - {pretty_model_name(unsup_model)}"] = run_scenario(
                                        auto_df,
                                        current_user,
                                        entry.get("display_name", entry["name"]),
                                        entry.get("dataset_id"),
                                        f"unsupervised_{unsup_model}",
                                        normal_label,
                                        [],
                                        auto_test_size,
                                        run_cross_validation=True,
                                        cv_folds=DEFAULT_CV_FOLDS,
                                        tf_epochs=DEFAULT_TF_EPOCHS,
                                        tf_batch_size=DEFAULT_TF_BATCH_SIZE,
                                        unsupervised_model=unsup_model,
                                        progress_callback=on_auto_progress,
                                    )
                            st.success("Auto-train completed.")
                            auto_progress.progress(1.0)
                            auto_elapsed = (datetime.now() - auto_start).total_seconds()
                            auto_status.success(f"Auto-train completed in {auto_elapsed:.0f}s")
                            for name, board in results.items():
                                plot_metric_views(name, board)
                            write_activity_log(
                                current_user,
                                "training",
                                "auto_train_after_register",
                                "Auto-train completed after dataset registration.",
                                target_type="dataset",
                                target_name=str(entry.get("display_name", entry.get("name", dataset_name))),
                                details={
                                    "dataset_id": entry.get("dataset_id"),
                                    "elapsed_seconds": round(auto_elapsed, 2),
                                    "result_sections": list(results.keys()),
                                },
                            )
                        except Exception as exc:
                            st.error(f"Auto-train failed: {exc}")
                            write_activity_log(
                                current_user,
                                "training",
                                "auto_train_after_register",
                                "Auto-train failed after dataset registration.",
                                status="error",
                                target_type="dataset",
                                target_name=str(entry.get("display_name", entry.get("name", dataset_name))),
                                details={"dataset_id": entry.get("dataset_id"), "error": str(exc)},
                            )
                    else:
                        for err in validation.errors:
                            st.error(err)

    st.markdown("### Registered Datasets")
    datasets = list_datasets(current_user)
    ds_sort_cols = st.columns([2, 1])
    dataset_sort_by = ds_sort_cols[0].selectbox(
        "Sort datasets by",
        ["registered_at", "rows", "name", "version"],
        index=0,
        key="registry_dataset_sort",
    )
    dataset_sort_asc = ds_sort_cols[1].checkbox("Ascending", value=False, key="registry_dataset_sort_asc")
    datasets_sorted = sort_dataset_entries(datasets, dataset_sort_by, dataset_sort_asc) if datasets else []
    if datasets:
        table = pd.DataFrame(datasets_sorted).copy()
        if not table.empty:
            table["label"] = table.apply(lambda r: dataset_label(r.to_dict()), axis=1)
            show_cols = [c for c in ["dataset_id", "base_name", "version", "rows", "columns", "registered_at", "file_path"] if c in table.columns]
            st.dataframe(table[show_cols] if show_cols else table, use_container_width=True, hide_index=True)
    else:
        st.info("No datasets registered yet.")

    if datasets_sorted:
        st.markdown("### Manage Datasets")
        ds_manage_options = {dataset_label(d): d for d in datasets_sorted}
        ds_manage_key = st.selectbox("Select dataset to rename/delete", list(ds_manage_options.keys()), key="ds_manage_select")
        ds_manage = ds_manage_options[ds_manage_key]
        new_ds_name = st.text_input(
            "New dataset name",
            value=str(ds_manage.get("base_name", ds_manage.get("name", ""))),
            key="ds_new_name",
        )
        c1, c2 = st.columns(2)
        if c1.button("Rename Dataset", key="ds_rename_btn"):
            ok, msg = rename_dataset(str(ds_manage.get("dataset_id")), new_ds_name, current_user)
            if ok:
                write_activity_log(
                    current_user,
                    "dataset",
                    "rename_dataset",
                    "Renamed dataset.",
                    target_type="dataset",
                    target_name=str(ds_manage.get("display_name", ds_manage.get("name", ""))),
                    details={"dataset_id": ds_manage.get("dataset_id"), "new_name": new_ds_name},
                )
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

        confirm_ds_delete = st.checkbox("Confirm dataset delete", value=False, key="ds_delete_confirm")
        if c2.button("Delete Dataset", key="ds_delete_btn", disabled=not confirm_ds_delete):
            ok, msg = delete_dataset(str(ds_manage.get("dataset_id")), current_user)
            if ok:
                write_activity_log(
                    current_user,
                    "dataset",
                    "delete_dataset",
                    "Deleted dataset.",
                    target_type="dataset",
                    target_name=str(ds_manage.get("display_name", ds_manage.get("name", ""))),
                    details={"dataset_id": ds_manage.get("dataset_id")},
                )
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

        st.markdown("### Sync Artifact Dataset Labels")
        st.caption(
            "Use this once if old model artifacts still show previous dataset names after renaming."
        )
        sync_registry = build_model_registry(list_artifacts(current_user), datasets_sorted, current_user)
        if sync_registry.empty:
            st.info("No model artifacts available for sync.")
        else:
            old_label_options = sorted(sync_registry["dataset_name"].dropna().astype(str).unique().tolist())
            target_ds_options = {dataset_label(d): d for d in datasets_sorted}
            s1, s2 = st.columns(2)
            from_label = s1.selectbox(
                "Current label in artifacts",
                old_label_options,
                key="ds_sync_from_label",
            )
            to_ds_key = s2.selectbox(
                "Target dataset label",
                list(target_ds_options.keys()),
                key="ds_sync_target_label",
            )
            to_ds = target_ds_options[to_ds_key]
            target_label_value = str(to_ds.get("display_name", to_ds.get("name", "dataset")))
            target_dataset_id = str(to_ds.get("dataset_id", ""))
            if st.button("Sync Labels in Artifacts", key="ds_sync_artifact_labels"):
                ok, msg = sync_artifact_dataset_label(
                    from_label=from_label,
                    to_label=target_label_value,
                    dataset_id=target_dataset_id,
                    user_id=current_user,
                )
                if ok:
                    write_activity_log(
                        current_user,
                        "dataset",
                        "sync_artifact_dataset_labels",
                        "Synced dataset labels across model artifacts.",
                        target_type="dataset",
                        target_name=target_label_value,
                        details={"from_label": from_label, "to_label": target_label_value, "dataset_id": target_dataset_id},
                    )
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    st.divider()
    st.subheader("Add New Data to Existing Training Dataset")
    if not datasets:
        st.info("Register at least one base dataset first.")
    else:
        base_options = {dataset_label(d): d for d in datasets_sorted}
        base_key = st.selectbox("Select base dataset", list(base_options.keys()), key="base_dataset_select")
        base_dataset = base_options[base_key]
        base_df = load_dataset(base_dataset["file_path"])

        new_batch_upload = st.file_uploader(
            "Upload new CSV batch to append",
            type=["csv"],
            key="new_batch_upload",
        )
        st.caption("Label mapping is auto-applied on new batch (0-5 -> fault names).")

        if new_batch_upload is not None:
            new_batch_df = pd.read_csv(new_batch_upload)
            new_batch_df, _ = apply_optional_time_window_selector(
                new_batch_df,
                key_prefix="new_batch_upload",
                label_text="Select particular time window for new batch",
            )
            if new_batch_df.empty:
                st.warning("No rows left in new batch after time filtering. Adjust time range.")
                st.stop()
            if TARGET_COLUMN in new_batch_df.columns:
                new_batch_df[TARGET_COLUMN] = new_batch_df[TARGET_COLUMN].apply(map_label_name)
            if TARGET_COLUMN in base_df.columns:
                base_df_for_check = base_df.copy()
                base_df_for_check[TARGET_COLUMN] = base_df_for_check[TARGET_COLUMN].apply(map_label_name)
            else:
                base_df_for_check = base_df.copy()

            st.write("New batch preview", new_batch_df.head())
            st.write(f"New batch shape: {new_batch_df.shape[0]} rows x {new_batch_df.shape[1]} columns")

            batch_validation = validate_new_training_batch(base_df_for_check, new_batch_df, TARGET_COLUMN)
            for err in batch_validation.errors:
                st.error(err)
            for warn in batch_validation.warnings:
                st.warning(warn)

            if batch_validation.is_valid:
                merged_name = f"{base_dataset.get('base_name', base_dataset['name'])}_augmented"
                if st.button("Approve and Add New Data", type="primary", key="approve_add_data"):
                    aligned_new = new_batch_df[[c for c in base_df_for_check.columns if c in new_batch_df.columns]].copy()
                    aligned_new = aligned_new.reindex(columns=base_df_for_check.columns)
                    merged_df = pd.concat([base_df_for_check, aligned_new], ignore_index=True)
                    entry = register_dataset(merged_name, f"merged_{new_batch_upload.name}", merged_df, user_id=current_user)
                    st.success(
                        f"New training dataset created: {entry['name']} "
                        f"with {entry['rows']} total rows."
                    )
                    st.caption("You can now train using this new merged dataset.")
                    write_activity_log(
                        current_user,
                        "dataset",
                        "append_new_training_data",
                        "Added new batch to existing dataset and created augmented dataset.",
                        target_type="dataset",
                        target_name=str(entry.get("display_name", entry.get("name", merged_name))),
                        details={
                            "dataset_id": entry.get("dataset_id"),
                            "base_dataset": base_dataset.get("display_name", base_dataset.get("name")),
                            "new_batch_file": new_batch_upload.name,
                            "base_rows": int(len(base_df_for_check)),
                            "new_rows": int(len(new_batch_df)),
                            "merged_rows": int(len(merged_df)),
                        },
                    )

if active_section == "Data Analysis":
    show_data_analysis_page(current_user)

if active_section == "Training Lab":
    st.subheader("Training Lab")
    if not tensorflow_available:
        st.warning("TensorFlow models are not available. Install tensorflow + scikeras to enable Dense and LSTM.")

    datasets = list_datasets(current_user)
    if not datasets:
        st.warning("Register at least one dataset first.")
    else:
        ds_sort_cols = st.columns([2, 1])
        train_ds_sort_by = ds_sort_cols[0].selectbox(
            "Sort training datasets by",
            ["registered_at", "rows", "name", "version"],
            index=0,
            key="train_ds_sort",
        )
        train_ds_sort_asc = ds_sort_cols[1].checkbox("Ascending", value=False, key="train_ds_sort_asc")
        datasets_sorted = sort_dataset_entries(datasets, train_ds_sort_by, train_ds_sort_asc)

        dataset_options = {dataset_label(d): d for d in datasets_sorted}
        selected_key = st.selectbox("Select dataset", list(dataset_options.keys()))
        selected_dataset = dataset_options[selected_key]

        raw_df = load_dataset(selected_dataset["file_path"])
        st.write("Dataset shape:", raw_df.shape)
        st.write(f"Target column fixed as `{TARGET_COLUMN}`")
        if TARGET_COLUMN not in raw_df.columns:
            st.error(f"Required target column '{TARGET_COLUMN}' not found.")
            st.stop()

        st.caption("Label mapping is auto-applied for training (0-5 -> fault names).")
        train_df = prepare_train_df(raw_df, use_mapping=True)

        labels = sorted(train_df[TARGET_COLUMN].dropna().astype(str).unique().tolist())
        if not labels:
            st.error("No valid labels found in target column after mapping.")
            st.stop()
        normal_default = labels.index("Normal_Mode") if "Normal_Mode" in labels else 0
        normal_label = labels[normal_default]

        execution_mode = st.radio(
            "Execution mode",
            ["Train selected models", "Train all available models"],
            horizontal=True,
            index=0,
        )
        test_size = st.slider("Test ratio", 0.1, 0.4, 0.2, 0.05)
        with st.expander("Training Quality Controls", expanded=False):
            run_cv = st.checkbox(
                "Run stratified K-Fold validation (recommended)",
                value=True,
                help="Adds stronger quality checks and helps detect overfit/underfit risk.",
            )
            cv_folds = st.slider(
                "K-Folds",
                min_value=3,
                max_value=10,
                value=DEFAULT_CV_FOLDS,
                step=1,
                disabled=not run_cv,
            )
            tf_epochs = st.slider(
                "TensorFlow epochs",
                min_value=10,
                max_value=300,
                value=DEFAULT_TF_EPOCHS,
                step=10,
                help="Higher epochs can improve convergence but increase training time.",
            )
            tf_batch_size = st.selectbox("TensorFlow batch size", [32, 64, 128, 256], index=1)

        force_all_models = execution_mode == "Train all available models"
        with st.expander("1) Supervised Models", expanded=True):
            enable_supervised = st.checkbox("Enable supervised section", value=True, key="sup_enable")
            custom_supervised = st.multiselect(
                "Choose supervised models",
                options=available_supervised,
                default=available_supervised,
                key="sup_select",
                format_func=pretty_model_name,
                disabled=(not enable_supervised) or force_all_models,
            )
            if force_all_models and enable_supervised:
                st.caption("Execution mode is set to train all available supervised models.")

        with st.expander("2) Neural Network Models (TensorFlow + LSTM)", expanded=True):
            enable_neural = st.checkbox("Enable neural section", value=True, key="nn_enable")
            custom_neural = st.multiselect(
                "Choose neural models",
                options=available_neural,
                default=available_neural,
                key="nn_select",
                format_func=pretty_model_name,
                disabled=(not enable_neural) or force_all_models,
            )
            st.caption("TensorFlow models: `tensorflow_dense`, `tensorflow_lstm`")
            if force_all_models and enable_neural:
                st.caption("Execution mode is set to train all available neural models.")

        with st.expander("3) Unsupervised Models", expanded=True):
            enable_unsupervised = st.checkbox("Enable unsupervised section", value=True, key="unsup_enable")
            st.caption("`Normal label` below is used only for unsupervised models.")
            normal_label = st.selectbox(
                "Normal label (unsupervised only)",
                labels,
                index=normal_default,
                key="unsup_normal_label",
                disabled=not enable_unsupervised,
            )
            custom_unsupervised = st.multiselect(
                "Choose unsupervised models",
                options=available_unsupervised,
                default=available_unsupervised,
                key="unsup_select",
                format_func=pretty_model_name,
                disabled=(not enable_unsupervised) or force_all_models,
            )
            if force_all_models and enable_unsupervised:
                st.caption("Execution mode is set to train all available unsupervised models.")

        if execution_mode == "Train all available models":
            selected_supervised = list(available_supervised) if enable_supervised else []
            selected_neural = list(available_neural) if enable_neural else []
            selected_unsupervised = list(available_unsupervised) if enable_unsupervised else []
        else:
            selected_supervised = list(custom_supervised) if enable_supervised else []
            selected_neural = list(custom_neural) if enable_neural else []
            selected_unsupervised = list(custom_unsupervised) if enable_unsupervised else []

        selected_all_models = list(dict.fromkeys(selected_supervised + selected_neural))
        selected_unsupervised_models = list(dict.fromkeys(selected_unsupervised))
        st.caption(
            "Selected supervised: "
            + (", ".join(pretty_model_name(m) for m in selected_supervised) if selected_supervised else "none")
            + " | Selected neural: "
            + (", ".join(pretty_model_name(m) for m in selected_neural) if selected_neural else "none")
            + " | Selected unsupervised: "
            + (
                ", ".join(pretty_model_name(m) for m in selected_unsupervised_models)
                if selected_unsupervised_models
                else "none"
            )
        )

        manual_tuning = st.checkbox("Manual hyperparameter tuning (advanced)", value=False, key="manual_tuning_toggle")
        manual_model_params: dict[str, dict] = {}
        manual_unsupervised_params_map: dict[str, dict] = {}
        manual_param_errors: list[str] = []
        if manual_tuning:
            st.markdown("### Manual Hyperparameter Overrides")
            st.caption("Edit JSON params per selected model. If JSON is invalid, training is blocked.")
            param_defaults = default_model_hparam_overrides(tf_epochs=tf_epochs, tf_batch_size=tf_batch_size)
            for model_key in selected_all_models:
                default_json = json.dumps(param_defaults.get(model_key, {}), indent=2)
                raw = st.text_area(
                    f"{pretty_model_name(model_key)} params (JSON)",
                    value=default_json,
                    key=f"manual_param_{model_key}",
                    height=150,
                )
                try:
                    parsed = json.loads(raw.strip() or "{}")
                    if not isinstance(parsed, dict):
                        raise ValueError("JSON must be an object")
                    manual_model_params[model_key] = parsed
                except Exception as exc:
                    err = f"{pretty_model_name(model_key)}: invalid JSON ({exc})"
                    manual_param_errors.append(err)
                    st.error(err)

            unsup_defaults = default_unsupervised_hparam_overrides()
            for unsup_key in selected_unsupervised_models:
                unsup_default = json.dumps(unsup_defaults.get(unsup_key, {}), indent=2)
                raw_unsup = st.text_area(
                    f"{pretty_model_name(unsup_key)} params (JSON)",
                    value=unsup_default,
                    key=f"manual_param_unsup_{unsup_key}",
                    height=120,
                )
                try:
                    parsed_unsup = json.loads(raw_unsup.strip() or "{}")
                    if not isinstance(parsed_unsup, dict):
                        raise ValueError("JSON must be an object")
                    manual_unsupervised_params_map[unsup_key] = parsed_unsup
                except Exception as exc:
                    err = f"{pretty_model_name(unsup_key)}: invalid JSON ({exc})"
                    manual_param_errors.append(err)
                    st.error(err)

        validation = validate_training_dataframe(train_df, TARGET_COLUMN)
        for err in validation.errors:
            st.error(err)
        for warn in validation.warnings:
            st.warning(warn)

        if st.button("Start Training", type="primary", disabled=(not validation.is_valid) or bool(manual_param_errors)):
            try:
                if not selected_all_models and not selected_unsupervised_models:
                    raise ValueError("Select at least one model in supervised, neural, or unsupervised section.")

                write_activity_log(
                    current_user,
                    "training",
                    "start_training",
                    "Started model training run.",
                    target_type="dataset",
                    target_name=str(selected_dataset.get("display_name", selected_dataset.get("name", ""))),
                    details={
                        "dataset_id": selected_dataset.get("dataset_id"),
                        "execution_mode": execution_mode,
                        "test_ratio": float(test_size),
                        "run_cv": bool(run_cv),
                        "cv_folds": int(cv_folds),
                        "tf_epochs": int(tf_epochs),
                        "tf_batch_size": int(tf_batch_size),
                        "supervised_models": list(selected_supervised),
                        "neural_models": list(selected_neural),
                        "unsupervised_models": list(selected_unsupervised_models),
                        "manual_tuning": bool(manual_tuning),
                    },
                )

                per_model_steps = 1 + (cv_folds if run_cv else 0)
                total_steps = (len(selected_all_models) * per_model_steps) + len(selected_unsupervised_models)
                total_steps = max(total_steps, 1)

                progress_holder = st.progress(0)
                status_holder = st.empty()
                progress_counter = {"value": 0}
                start_ts = datetime.now()

                def on_progress(message: str) -> None:
                    progress_counter["value"] += 1
                    current = min(progress_counter["value"], total_steps)
                    progress_holder.progress(current / total_steps)
                    elapsed = (datetime.now() - start_ts).total_seconds()
                    eta_sec = (elapsed / current) * (total_steps - current) if current > 0 else 0.0
                    status_holder.info(
                        f"Step {current}/{total_steps}: {message} | "
                        f"Elapsed {elapsed:.0f}s | ETA {eta_sec:.0f}s"
                    )

                with st.spinner("Training and generating reports..."):
                    results: dict[str, pd.DataFrame] = {}
                    dataset_display_name = selected_dataset.get("display_name", selected_dataset["name"])
                    dataset_id = selected_dataset.get("dataset_id")
                    if selected_supervised:
                        supervised_params = (
                            {k: v for k, v in manual_model_params.items() if k in selected_supervised}
                            if manual_tuning
                            else None
                        )
                        results["Supervised Models"] = run_scenario(
                            train_df,
                            current_user,
                            dataset_display_name,
                            dataset_id,
                            "supervised_multiclass",
                            normal_label,
                            selected_supervised,
                            test_size,
                            run_cross_validation=run_cv,
                            cv_folds=cv_folds,
                            tf_epochs=tf_epochs,
                            tf_batch_size=tf_batch_size,
                            model_params=supervised_params,
                            unsupervised_params=None,
                            progress_callback=on_progress,
                        )
                    if selected_neural:
                        neural_params = (
                            {k: v for k, v in manual_model_params.items() if k in selected_neural}
                            if manual_tuning
                            else None
                        )
                        results["Neural Network Models"] = run_scenario(
                            train_df,
                            current_user,
                            dataset_display_name,
                            dataset_id,
                            "neural_multiclass",
                            normal_label,
                            selected_neural,
                            test_size,
                            run_cross_validation=run_cv,
                            cv_folds=cv_folds,
                            tf_epochs=tf_epochs,
                            tf_batch_size=tf_batch_size,
                            model_params=neural_params,
                            unsupervised_params=None,
                            progress_callback=on_progress,
                        )
                    for unsup_key in selected_unsupervised_models:
                        results[f"Unsupervised - {pretty_model_name(unsup_key)}"] = run_scenario(
                            train_df,
                            current_user,
                            dataset_display_name,
                            dataset_id,
                            f"unsupervised_{unsup_key}",
                            normal_label,
                            [],
                            test_size,
                            run_cross_validation=run_cv,
                            cv_folds=cv_folds,
                            tf_epochs=tf_epochs,
                            tf_batch_size=tf_batch_size,
                            model_params=None,
                            unsupervised_params=(
                                manual_unsupervised_params_map.get(unsup_key, {})
                                if manual_tuning
                                else None
                            ),
                            unsupervised_model=unsup_key,
                            progress_callback=on_progress,
                        )

                st.success("Training completed.")
                progress_holder.progress(1.0)
                total_elapsed = (datetime.now() - start_ts).total_seconds()
                status_holder.success(f"Training complete. Total elapsed time: {total_elapsed:.0f}s")
                for scenario_name, board in results.items():
                    plot_metric_views(scenario_name, board)

                report_df = combined_report(results)
                best_rows: list[dict] = []
                if not report_df.empty and "f1_macro" in report_df.columns:
                    temp_report = report_df.copy()
                    temp_report["f1_macro"] = pd.to_numeric(temp_report["f1_macro"], errors="coerce")
                    best_rows = (
                        temp_report.sort_values(by="f1_macro", ascending=False, na_position="last")
                        .head(3)[["scenario_name", "model_name", "f1_macro"]]
                        .to_dict(orient="records")
                    )
                write_activity_log(
                    current_user,
                    "training",
                    "complete_training",
                    "Training run completed successfully.",
                    target_type="dataset",
                    target_name=str(selected_dataset.get("display_name", selected_dataset.get("name", ""))),
                    details={
                        "dataset_id": selected_dataset.get("dataset_id"),
                        "elapsed_seconds": round(total_elapsed, 2),
                        "report_rows": int(len(report_df)),
                        "best_models": best_rows,
                    },
                )
                if not report_df.empty:
                    show_best_by_category(report_df)
                    st.markdown("### Consolidated Training Report")
                    st.dataframe(report_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Report CSV",
                        data=report_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"training_report_{selected_dataset['name']}.csv",
                        mime="text/csv",
                    )
                    report_json = report_df.to_dict(orient="records")
                    st.download_button(
                        "Download Report JSON",
                        data=json.dumps(report_json, indent=2),
                        file_name=f"training_report_{selected_dataset['name']}.json",
                        mime="application/json",
                    )
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                write_activity_log(
                    current_user,
                    "training",
                    "complete_training",
                    "Training run failed.",
                    status="error",
                    target_type="dataset",
                    target_name=str(selected_dataset.get("display_name", selected_dataset.get("name", ""))),
                    details={"dataset_id": selected_dataset.get("dataset_id"), "error": str(exc)},
                )

if active_section == "Model Registry":
    show_model_registry_page(current_user)

if active_section == "Super Training":
    show_super_training_page(current_user)

if active_section == "Import Model":
    show_import_model_page(current_user)

if active_section == "Operations Dashboard":
    show_operations_dashboard(current_user)

if active_section == "Multi-Model Compare":
    show_multi_model_compare_page(current_user)

if active_section == "Inference":
    st.subheader("Inference and Model Diagnostics")
    artifact_paths = list_artifacts(current_user)
    if not artifact_paths:
        st.warning("No model artifacts found. Train or import models first.")
    else:
        infer_registry = build_model_registry(artifact_paths, list_datasets(current_user), current_user)
        if infer_registry.empty:
            artifact_options = {f"{idx + 1}. {p.name}": str(p) for idx, p in enumerate(artifact_paths)}
        else:
            model_cat = st.selectbox(
                "Model category for inference",
                ["all", "supervised", "neural_network", "tensorflow", "unsupervised"],
                index=1,
                key="infer_cat",
            )
            infer_df = infer_registry.copy()
            infer_df["model_display"] = infer_df.apply(
                lambda r: display_model_name(str(r["model_name"]), r.get("custom_name")),
                axis=1,
            )
            if model_cat != "all":
                infer_df = infer_df[infer_df["model_family"] == model_cat]
            infer_source_filter = st.selectbox(
                "Model source",
                ["all", "trained", "imported"],
                index=0,
                key="infer_source_filter",
            )
            if infer_source_filter != "all":
                infer_df = infer_df[infer_df["model_source"] == infer_source_filter]
            ds_filter_options = ["all"] + sorted(infer_df["dataset_name"].dropna().astype(str).unique().tolist())
            infer_dataset_filter = st.selectbox("Dataset filter", ds_filter_options, index=0, key="infer_ds_filter")
            if infer_dataset_filter != "all":
                infer_df = infer_df[infer_df["dataset_name"] == infer_dataset_filter]
            infer_sort_by = st.selectbox(
                "Sort models by",
                ["created_at_dt", "accuracy", "f1_macro", "dataset_rows", "unseen_pass_rate", "model_source"],
                index=0,
                key="infer_sort",
            )
            infer_sort_asc = st.checkbox("Ascending sort", value=False, key="infer_sort_asc")
            infer_df = infer_df.sort_values(by=infer_sort_by, ascending=infer_sort_asc, na_position="last")
            if infer_df.empty:
                st.warning("No models available for this category.")
                st.stop()
            artifact_options = {
                (
                    f"{r['model_id']} | {r['model_display']} | ds={r['dataset_name']} "
                    f"| acc={float(r['accuracy']):.2f} | {str(r['created_at'])[:19]}"
                ): r["artifact_path"]
                for _, r in infer_df.iterrows()
            }

        chosen_artifact_label = st.selectbox("Select model artifact", list(artifact_options.keys()))
        selected_artifact_path = artifact_options[chosen_artifact_label]
        artifact = load_artifact(selected_artifact_path)
        with st.expander("Manage Selected Model", expanded=False):
            rename_value = st.text_input(
                "New model display name",
                value=display_model_name(artifact.get("model_name", "model"), artifact.get("custom_name")),
                key="infer_rename_model_name",
            )
            r1, r2 = st.columns(2)
            if r1.button("Rename Model", key="infer_rename_model_btn"):
                ok, msg = rename_artifact_display_name(selected_artifact_path, rename_value)
                if ok:
                    write_activity_log(
                        current_user,
                        "model",
                        "rename_model",
                        "Renamed model from Inference section.",
                        target_type="model",
                        target_name=str(artifact.get("model_id", Path(selected_artifact_path).name)),
                        details={"new_display_name": rename_value, "dataset_name": artifact.get("dataset_name")},
                    )
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
            confirm_delete = st.checkbox(
                "Confirm delete selected model artifact",
                value=False,
                key="infer_delete_model_confirm",
            )
            if r2.button("Delete Model", key="infer_delete_model_btn", disabled=not confirm_delete):
                ok, msg = delete_artifact(selected_artifact_path)
                if ok:
                    write_activity_log(
                        current_user,
                        "model",
                        "delete_model",
                        "Deleted model from Inference section.",
                        target_type="model",
                        target_name=str(artifact.get("model_id", Path(selected_artifact_path).name)),
                        details={"dataset_name": artifact.get("dataset_name"), "artifact_path": selected_artifact_path},
                    )
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        st.json(
            {
                "dataset_name": artifact["dataset_name"],
                "scenario": artifact["scenario"],
                "model_name": display_model_name(artifact["model_name"], artifact.get("custom_name")),
                "model_id": artifact.get("model_id"),
                "model_version": artifact.get("model_version"),
                "model_group": artifact.get("model_group", "unsupervised"),
                "metrics": artifact["metrics"],
                "created_at": artifact["created_at"],
            }
        )
        if artifact.get("type") == "unsupervised":
            st.warning(
                "This is an unsupervised anomaly model. It can flag unknown/anomaly, "
                "but it cannot classify exact fault type."
            )

        if artifact.get("classification_report"):
            report_df = pd.DataFrame(artifact["classification_report"]).T.reset_index().rename(columns={"index": "class"})
            st.markdown("### Classification Report")
            st.dataframe(report_df, use_container_width=True, hide_index=True)

        if artifact.get("confusion_matrix"):
            cm = pd.DataFrame(
                artifact["confusion_matrix"],
                index=artifact.get("label_classes", []),
                columns=artifact.get("label_classes", []),
            )
            cm_fig = px.imshow(cm, text_auto=True, color_continuous_scale="Teal", title="Confusion Matrix")
            st.plotly_chart(cm_fig, use_container_width=True)

        uploaded_inference = st.file_uploader("Upload CSV for prediction", type=["csv"], key="infer_upload")
        if uploaded_inference is not None:
            incoming_df = pd.read_csv(uploaded_inference)
            incoming_df, _ = apply_optional_time_window_selector(
                incoming_df,
                key_prefix="inference_upload",
                label_text="Select particular time window for inference input",
            )
            if incoming_df.empty:
                st.warning("No rows left after time filtering. Adjust range to run inference.")
                st.stop()
            validation = validate_inference_dataframe(incoming_df, artifact["feature_columns"])
            for err in validation.errors:
                st.error(err)
            for warn in validation.warnings:
                st.warning(warn)

            if validation.is_valid and st.button("Run Inference", type="primary"):
                infer_progress = st.progress(0)
                infer_status = st.empty()
                infer_start = datetime.now()
                write_activity_log(
                    current_user,
                    "inference",
                    "start_inference",
                    "Started inference run.",
                    target_type="model",
                    target_name=str(artifact.get("model_id", Path(selected_artifact_path).name)),
                    details={
                        "dataset_name": artifact.get("dataset_name"),
                        "uploaded_file": uploaded_inference.name,
                        "rows": int(len(incoming_df)),
                    },
                )

                def on_infer_progress(current: int, total: int, message: str) -> None:
                    total = max(total, 1)
                    infer_progress.progress(min(current / total, 1.0))
                    elapsed = (datetime.now() - infer_start).total_seconds()
                    eta_sec = (elapsed / current) * (total - current) if current > 0 else 0.0
                    infer_status.info(
                        f"Inference {current}/{total}: {message} | Elapsed {elapsed:.0f}s | ETA {eta_sec:.0f}s"
                    )

                out = run_inference(artifact, incoming_df, progress_callback=on_infer_progress, chunk_size=1024)
                merged = pd.concat([incoming_df.reset_index(drop=True), out], axis=1)
                if "predicted_label" in merged.columns:
                    merged["predicted_fault_code"] = merged["predicted_label"].apply(map_label_code)
                    merged["predicted_fault_name"] = merged["predicted_label"].apply(map_label_name)
                st.dataframe(merged.head(1500), use_container_width=True)
                infer_progress.progress(1.0)
                infer_elapsed = (datetime.now() - infer_start).total_seconds()
                infer_status.success(f"Inference completed in {infer_elapsed:.0f}s")

                if "prediction_status" in merged.columns:
                    status_counts = merged["prediction_status"].value_counts().to_dict()
                    st.caption(
                        "Prediction status: "
                        + ", ".join(f"{k}={v}" for k, v in status_counts.items())
                    )
                if "predicted_fault_name" in merged.columns:
                    top_faults = merged["predicted_fault_name"].value_counts().head(6)
                    st.markdown("#### Predicted Fault Distribution")
                    st.bar_chart(top_faults)

                if "is_unknown" in merged.columns:
                    unknown_ratio = float(merged["is_unknown"].mean())
                    st.info(f"Unknown/anomaly ratio: {unknown_ratio:.2%}")
                    try:
                        log_inference_run(
                            selected_artifact_path,
                            total_rows=len(merged),
                            unknown_ratio=unknown_ratio,
                            user_id=current_user,
                        )
                    except Exception:
                        pass
                else:
                    unknown_ratio = float("nan")

                write_activity_log(
                    current_user,
                    "inference",
                    "complete_inference",
                    "Inference completed successfully.",
                    target_type="model",
                    target_name=str(artifact.get("model_id", Path(selected_artifact_path).name)),
                    details={
                        "dataset_name": artifact.get("dataset_name"),
                        "uploaded_file": uploaded_inference.name,
                        "rows": int(len(merged)),
                        "unknown_ratio": None if pd.isna(unknown_ratio) else round(float(unknown_ratio), 6),
                        "elapsed_seconds": round(infer_elapsed, 2),
                    },
                )

                st.download_button(
                    "Download Predictions CSV",
                    data=merged.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_with_flags.csv",
                    mime="text/csv",
                )

if active_section == "R&D Lab":
    show_rnd_lab(current_user)

if active_section == "Reports & Downloads":
    show_download_center(current_user)

if active_section == "Logs":
    show_logs_page(current_user)

if active_section == "Help":
    show_help_page()

if active_section != "Operations Dashboard":
    st.session_state.pop("_ops_last_alert_event_key", None)

if active_section != "Multi-Model Compare":
    for mmc_key in [
        "mmc_results",
        "mmc_run_token",
        "mmc_input_name",
        "_inline_alert_last_key",
    ]:
        st.session_state.pop(mmc_key, None)

if active_section != "Operations Dashboard":
    footer_html = f"""
    <div class="app-static-footer">
      <div class="footer-row">
        <span><strong>User:</strong> {current_user} &nbsp;|&nbsp; <strong>Login:</strong> {login_time}</span>
        <span><strong>Fault Label Mapping:</strong> 0 Normal_Mode | 1 Seal Failure | 2 Bearing | 3 Shaft Misalignment | 4 Unbalance_impeller | 5 Cavitation</span>
        <span><strong>Datasets:</strong> {datasets_count} &nbsp;|&nbsp; <strong>Models:</strong> {artifacts_count}</span>
      </div>
      <div class="footer-row footer-note">
        Local-only deployment: all data and model artifacts remain on this device.
      </div>
    </div>
    """
    st.markdown(footer_html, unsafe_allow_html=True)



