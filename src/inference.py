from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def run_inference(
    artifact: dict,
    df: pd.DataFrame,
    progress_callback: Callable[[int, int, str], None] | None = None,
    chunk_size: int = 1024,
) -> pd.DataFrame:
    feature_columns: list[str] = artifact["feature_columns"]
    X = df[feature_columns].copy().apply(pd.to_numeric, errors="coerce")
    total_rows = len(X)
    chunk_size = max(int(chunk_size), 1)
    num_chunks = max((total_rows + chunk_size - 1) // chunk_size, 1)
    total_steps = 1 + num_chunks

    if progress_callback is not None:
        progress_callback(1, total_steps, "Preprocessing features")
    X_processed = artifact["preprocessor"].transform(X)
    
    # Ensure X_processed is a dense 2D numpy array (required for all models, especially TensorFlow)
    # ColumnTransformer might return sparse matrix or wrong shape in edge cases
    if hasattr(X_processed, "toarray"):  # Sparse matrix check
        X_processed = X_processed.toarray()
    if X_processed.ndim == 1:
        X_processed = X_processed.reshape(-1, 1)
    elif X_processed.ndim != 2:
        X_processed = np.atleast_2d(X_processed)

    if artifact["type"] == "supervised":
        model = artifact["model"]
        encoder = artifact["label_encoder"]
        pred_parts: list[np.ndarray] = []
        conf_parts: list[np.ndarray] = []

        for i in range(num_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, total_rows)
            chunk = X_processed[start:end]
            try:
                predictions = model.predict(chunk)
                pred_parts.append(predictions)
            except Exception as e:
                raise Exception(f"Model prediction failed on batch {i} with chunk shape {chunk.shape}: {e}") from e
            
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(chunk)
                    if isinstance(proba, np.ndarray) and proba.ndim == 2 and proba.shape[0] == chunk.shape[0]:
                        conf_parts.append(np.max(proba, axis=1))
                except Exception:
                    # If predict_proba fails, skip confidence calculation
                    pass
            if progress_callback is not None:
                progress_callback(i + 2, total_steps, f"Predicting batch {i + 1}/{num_chunks}")

        pred_encoded = np.concatenate(pred_parts) if pred_parts else np.array([], dtype=int)
        labels = encoder.inverse_transform(pred_encoded.astype(int)) if len(pred_encoded) else np.array([])

        result = pd.DataFrame({"predicted_label": labels.tolist()})
        if conf_parts:
            result["confidence"] = np.concatenate(conf_parts)
        else:
            result["confidence"] = np.nan

        detector = artifact.get("unknown_detector")
        threshold = artifact.get("unknown_threshold")
        conf_threshold = artifact.get("confidence_threshold")
        policy = artifact.get("unknown_policy", {})
        fallback_max_unknown_ratio = float(policy.get("fallback_max_unknown_ratio", 0.95))
        if detector is not None and threshold is not None:
            scores = detector.score_samples(X_processed)
            result["unknown_score"] = scores
            score_unknown = scores < float(threshold)
            if "confidence" in result.columns and conf_threshold is not None and not result["confidence"].isna().all():
                conf_unknown = result["confidence"].to_numpy() < float(conf_threshold)
                is_unknown = np.logical_and(score_unknown, conf_unknown)
                if float(np.mean(is_unknown)) > fallback_max_unknown_ratio:
                    # Safety fallback: avoid degenerate all-unknown behaviour.
                    is_unknown = conf_unknown
            else:
                is_unknown = score_unknown
                if float(np.mean(is_unknown)) > fallback_max_unknown_ratio:
                    # Legacy artifact fallback when no confidence threshold exists.
                    dynamic_thresh = float(np.quantile(scores, 0.05))
                    is_unknown = scores < dynamic_thresh
            result["is_unknown"] = is_unknown
        else:
            result["unknown_score"] = np.nan
            result["is_unknown"] = False
        result["prediction_status"] = np.where(
            result["is_unknown"], "unseen_or_out_of_distribution", "matched_known_fault"
        )

        return result

    model = artifact["model"]
    pred_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, total_rows)
        chunk = X_processed[start:end]
        try:
            pred_parts.append(model.predict(chunk))
            score_parts.append(model.score_samples(chunk))
        except Exception as e:
            raise Exception(f"Model prediction failed on batch {i} with chunk shape {chunk.shape}: {e}") from e
        if progress_callback is not None:
            progress_callback(i + 2, total_steps, f"Predicting batch {i + 1}/{num_chunks}")

    pred = np.concatenate(pred_parts) if pred_parts else np.array([], dtype=int)
    scores = np.concatenate(score_parts) if score_parts else np.array([], dtype=float)
    result = pd.DataFrame(
        {
            "predicted_label": np.where(pred == -1, "anomaly", artifact.get("normal_label", "normal")),
            "is_unknown": pred == -1,
            "confidence": np.nan,
            "unknown_score": scores,
        }
    )
    result["prediction_status"] = np.where(
        result["is_unknown"], "unseen_or_out_of_distribution", "matched_known_fault"
    )
    return result
