from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler


def detect_time_like_columns(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    exclude = exclude or set()
    time_cols: list[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        sample = df[col].dropna().astype(str).head(250)
        if sample.empty:
            continue
        parse_ratio = float(pd.to_datetime(sample, errors="coerce").notna().mean())
        hint = str(col).lower()
        if parse_ratio >= 0.95 or (any(k in hint for k in ["time", "date", "timestamp"]) and parse_ratio >= 0.3):
            time_cols.append(col)
    return time_cols


def prepare_numeric_frame(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    y = df[target_col].astype(str).copy()
    X = df.drop(columns=[target_col]).copy()
    time_cols = detect_time_like_columns(X)
    if time_cols:
        X = X.drop(columns=time_cols)
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y, time_cols


def _align_and_standardize(
    old_X: pd.DataFrame,
    new_X: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str], pd.Series, pd.Series]:
    if new_X is None:
        shared = list(old_X.columns)
        old_num = old_X[shared].copy()
        old_med = old_num.median(numeric_only=True)
        old_num = old_num.fillna(old_med)
        old_mean = old_num.mean()
        old_std = old_num.std().replace(0, np.nan).fillna(1.0)
        old_z = (old_num - old_mean) / (old_std + 1e-6)
        return old_z, None, shared, old_mean, old_std

    shared = [c for c in old_X.columns if c in new_X.columns]
    if not shared:
        return pd.DataFrame(), pd.DataFrame(), [], pd.Series(dtype=float), pd.Series(dtype=float)

    old_num = old_X[shared].copy()
    new_num = new_X[shared].copy()
    old_med = old_num.median(numeric_only=True)
    old_num = old_num.fillna(old_med)
    new_num = new_num.fillna(old_med)

    old_mean = old_num.mean()
    old_std = old_num.std().replace(0, np.nan).fillna(1.0)
    old_z = (old_num - old_mean) / (old_std + 1e-6)
    new_z = (new_num - old_mean) / (old_std + 1e-6)
    return old_z, new_z, shared, old_mean, old_std


def label_centroids(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    frame = X.copy()
    frame["_label_"] = y.values
    centroids = frame.groupby("_label_", dropna=False).mean(numeric_only=True)
    centroids = centroids.fillna(0.0)
    return centroids


def label_distance_matrix(centroids: pd.DataFrame) -> pd.DataFrame:
    if centroids.empty:
        return pd.DataFrame()
    d = euclidean_distances(centroids.values, centroids.values)
    return pd.DataFrame(d, index=centroids.index, columns=centroids.index)


def label_similarity_matrix(centroids: pd.DataFrame) -> pd.DataFrame:
    # Distance-derived similarity to avoid near-1.0 saturation from cosine on centroids.
    dist = label_distance_matrix(centroids)
    if dist.empty:
        return pd.DataFrame()
    sim = np.exp(-dist.values)
    return pd.DataFrame(sim, index=dist.index, columns=dist.columns)


def baseline_label_separation(old_X: pd.DataFrame, old_y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    old_z, _, _, _, _ = _align_and_standardize(old_X, None)
    centroids = label_centroids(old_z, old_y)
    dist = label_distance_matrix(centroids)
    sim = label_similarity_matrix(centroids)
    if dist.empty:
        return dist, sim, {"avg_distance": np.nan, "closest_pair": None, "closest_distance": np.nan}

    pairs = []
    labels = dist.index.tolist()
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append((labels[i], labels[j], float(dist.iloc[i, j])))
    if not pairs:
        return dist, sim, {"avg_distance": 0.0, "closest_pair": None, "closest_distance": 0.0}
    closest = min(pairs, key=lambda x: x[2])
    summary = {
        "avg_distance": float(np.mean([p[2] for p in pairs])),
        "closest_pair": (closest[0], closest[1]),
        "closest_distance": float(closest[2]),
    }
    return dist, sim, summary


def old_new_label_similarity(
    old_X: pd.DataFrame,
    old_y: pd.Series,
    new_X: pd.DataFrame,
    new_y: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    old_z, new_z, shared, _, _ = _align_and_standardize(old_X, new_X)
    if not shared:
        return pd.DataFrame(), pd.DataFrame()

    old_cent = label_centroids(old_z, old_y)
    new_cent = label_centroids(new_z, new_y)
    dist = euclidean_distances(old_cent.values, new_cent.values)
    sim = np.exp(-dist)
    dist_df = pd.DataFrame(dist, index=old_cent.index, columns=new_cent.index)
    sim_df = pd.DataFrame(sim, index=old_cent.index, columns=new_cent.index)
    return sim_df, dist_df


def same_label_continuity_table(sim_df: pd.DataFrame, dist_df: pd.DataFrame) -> pd.DataFrame:
    if sim_df.empty or dist_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    new_labels = sim_df.columns.tolist()
    old_labels = sim_df.index.tolist()
    common = sorted(list(set(new_labels).intersection(set(old_labels))))
    for lbl in common:
        dist_col = dist_df[lbl]
        best_old = str(dist_col.idxmin())
        best_dist = float(dist_col.min())
        same_dist = float(dist_df.loc[lbl, lbl])
        same_match_pct = float(100.0 / (1.0 + same_dist))
        best_match_pct = float(100.0 / (1.0 + best_dist))
        rows.append(
            {
                "label": lbl,
                "centroid_distance_same_label": same_dist,
                "centroid_top_old_pattern": best_old,
                "centroid_distance_top_pattern": best_dist,
                "centroid_same_label_match_pct": same_match_pct,
                "centroid_top_pattern_match_pct": best_match_pct,
                "centroid_distance_gap": float(same_dist - best_dist),
                "same_label_is_best": bool(best_old == lbl),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["continuity_status"] = np.where(
        out["same_label_is_best"],
        "ok",
        "needs_review",
    )
    status_rank = {"ok": 0, "needs_review": 1}
    out["_status_rank"] = out["continuity_status"].map(status_rank).fillna(2)
    out = out.sort_values(["_status_rank", "centroid_same_label_match_pct"], ascending=[True, False]).drop(
        columns=["_status_rank"]
    )
    return out.reset_index(drop=True)


def top_separating_features(X: pd.DataFrame, y: pd.Series, top_n: int = 20) -> pd.DataFrame:
    if X.empty:
        return pd.DataFrame(columns=["feature", "f_score"])
    clean = X.fillna(X.median(numeric_only=True))
    scores, _ = f_classif(clean, y)
    out = pd.DataFrame({"feature": clean.columns, "f_score": scores})
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out.sort_values("f_score", ascending=False).head(top_n).reset_index(drop=True)


def pca_projection(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    if X.empty or X.shape[1] < 2:
        return pd.DataFrame(columns=["pc1", "pc2", "label"])
    clean = X.fillna(X.median(numeric_only=True))
    scaled = StandardScaler().fit_transform(clean)
    emb = PCA(n_components=2, random_state=42).fit_transform(scaled)
    return pd.DataFrame({"pc1": emb[:, 0], "pc2": emb[:, 1], "label": y.values})


def old_vs_new_drift(old_X: pd.DataFrame, new_X: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    old_z, new_z, shared, _, _ = _align_and_standardize(old_X, new_X)
    if not shared or old_z.empty or new_z.empty:
        return pd.DataFrame(), {"avg_shift": np.nan, "high_drift_count": 0, "shared_features": 0}

    old_mean = old_z.mean()
    new_mean = new_z.mean()
    mean_shift = (new_mean - old_mean).abs()

    drift_df = pd.DataFrame(
        {
            "feature": shared,
            "old_mean_z": old_mean.values,
            "new_mean_z": new_mean.values,
            "mean_shift_sigma": mean_shift.values,
        }
    ).sort_values("mean_shift_sigma", ascending=False)
    drift_df["drift_level"] = np.where(
        drift_df["mean_shift_sigma"] >= 2.0,
        "high",
        np.where(drift_df["mean_shift_sigma"] >= 1.0, "medium", "low"),
    )

    summary = {
        "avg_shift": float(drift_df["mean_shift_sigma"].mean()),
        "high_drift_count": int((drift_df["drift_level"] == "high").sum()),
        "shared_features": int(len(shared)),
    }
    return drift_df.reset_index(drop=True), summary


def labelwise_feature_shift(
    old_X: pd.DataFrame,
    old_y: pd.Series,
    new_X: pd.DataFrame,
    new_y: pd.Series,
    top_n_per_label: int = 12,
) -> pd.DataFrame:
    old_z, new_z, shared, _, _ = _align_and_standardize(old_X, new_X)
    if not shared or old_z.empty or new_z.empty:
        return pd.DataFrame(
            columns=["label", "feature", "old_mean_z", "new_mean_z", "shift_sigma", "shift_level"]
        )

    old_lbl = old_y.astype(str)
    new_lbl = new_y.astype(str)
    old_cent = old_z.assign(_label_=old_lbl.values).groupby("_label_").mean(numeric_only=True)
    new_cent = new_z.assign(_label_=new_lbl.values).groupby("_label_").mean(numeric_only=True)
    common_labels = sorted(list(set(old_cent.index).intersection(set(new_cent.index))))
    if not common_labels:
        return pd.DataFrame(
            columns=["label", "feature", "old_mean_z", "new_mean_z", "shift_sigma", "shift_level"]
        )

    rows: list[dict[str, Any]] = []
    for lbl in common_labels:
        delta = (new_cent.loc[lbl] - old_cent.loc[lbl]).abs().sort_values(ascending=False).head(top_n_per_label)
        for feat, shift_val in delta.items():
            rows.append(
                {
                    "label": str(lbl),
                    "feature": str(feat),
                    "old_mean_z": float(old_cent.loc[lbl, feat]),
                    "new_mean_z": float(new_cent.loc[lbl, feat]),
                    "shift_sigma": float(shift_val),
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["shift_level"] = np.where(
        out["shift_sigma"] >= 2.0,
        "high",
        np.where(out["shift_sigma"] >= 1.0, "medium", "low"),
    )
    return out.sort_values(["label", "shift_sigma"], ascending=[True, False]).reset_index(drop=True)


def label_consistency_check(
    old_X: pd.DataFrame,
    old_y: pd.Series,
    new_X: pd.DataFrame,
    new_y: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    old_z, new_z, shared, _, _ = _align_and_standardize(old_X, new_X)
    if not shared or old_z.empty or new_z is None or new_z.empty:
        return pd.DataFrame(), {"checked_rows": 0, "mismatch_rate": np.nan}

    centroids = label_centroids(old_z, old_y)
    centroid_labels = centroids.index.tolist()
    centroid_values = centroids.values

    distances = np.sqrt(((new_z.values[:, None, :] - centroid_values[None, :, :]) ** 2).sum(axis=2))
    nearest_idx = np.argmin(distances, axis=1)
    matched_labels = [str(centroid_labels[i]) for i in nearest_idx]
    min_distance = distances[np.arange(len(new_z)), nearest_idx]
    sorted_dist = np.sort(distances, axis=1)
    margin = sorted_dist[:, 1] - sorted_dist[:, 0] if distances.shape[1] > 1 else np.zeros(len(new_z))

    result = pd.DataFrame(
        {
            "matched_pattern_label": matched_labels,
            "pattern_distance": min_distance,
            "match_margin": margin,
        }
    )
    if new_y is not None:
        given = new_y.astype(str).values
        result["given_label"] = given
        result["is_label_mismatch"] = result["given_label"] != result["matched_pattern_label"]
        mismatch_rate = float(result["is_label_mismatch"].mean())
    else:
        mismatch_rate = np.nan

    summary = {
        "checked_rows": int(len(result)),
        "mismatch_rate": mismatch_rate,
    }
    return result, summary


def mismatch_matrix(
    consistency_df: pd.DataFrame,
    expected_given_labels: list[str] | None = None,
    expected_matched_labels: list[str] | None = None,
) -> pd.DataFrame:
    if consistency_df.empty or "given_label" not in consistency_df.columns:
        return pd.DataFrame()
    ctab = pd.crosstab(
        consistency_df["given_label"],
        consistency_df["matched_pattern_label"],
        normalize="index",
    )
    if expected_given_labels:
        ctab = ctab.reindex(index=[str(x) for x in expected_given_labels], fill_value=0.0)
    if expected_matched_labels:
        ctab = ctab.reindex(columns=[str(x) for x in expected_matched_labels], fill_value=0.0)
    return ctab


def label_distribution_comparison(old_y: pd.Series, new_y: pd.Series) -> pd.DataFrame:
    old_cnt = old_y.value_counts(normalize=True).rename("old_pct")
    new_cnt = new_y.value_counts(normalize=True).rename("new_pct")
    comp = pd.concat([old_cnt, new_cnt], axis=1).fillna(0.0).reset_index()
    first_col = comp.columns[0]
    comp = comp.rename(columns={first_col: "label"})
    comp["delta_pct"] = comp["new_pct"] - comp["old_pct"]
    return comp.sort_values("label").reset_index(drop=True)
