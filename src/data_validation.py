from dataclasses import dataclass

import pandas as pd


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str]
    warnings: list[str]


def validate_training_dataframe(df: pd.DataFrame, target_column: str) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("Dataset is empty.")
    if target_column not in df.columns:
        errors.append(f"Target column '{target_column}' not found.")
        return ValidationResult(False, errors, warnings)

    if df[target_column].isna().all():
        errors.append("Target column has only missing values.")
    if df[target_column].nunique(dropna=True) < 2:
        errors.append("Need at least 2 classes in target column.")

    feature_columns = [c for c in df.columns if c != target_column]
    if not feature_columns:
        errors.append("No feature columns available after excluding target.")
    else:
        filtered_features: list[str] = []
        ignored_time_cols: list[str] = []
        for col in feature_columns:
            sample = df[col].dropna().astype(str).head(200)
            parse_ratio = 0.0
            if not sample.empty:
                parse_ratio = float(pd.to_datetime(sample, errors="coerce").notna().mean())
            name_hint = str(col).lower()
            if parse_ratio >= 0.95 or (any(k in name_hint for k in ["time", "date", "timestamp"]) and parse_ratio >= 0.3):
                ignored_time_cols.append(col)
            else:
                filtered_features.append(col)

        if ignored_time_cols:
            warnings.append(
                f"Ignored time/date columns for training: {ignored_time_cols[:10]}"
                f"{'...' if len(ignored_time_cols) > 10 else ''}"
            )

        if not filtered_features:
            errors.append("No usable numeric feature columns after excluding time/date columns.")
            return ValidationResult(False, errors, warnings)

        numeric_like = df[filtered_features].apply(pd.to_numeric, errors="coerce")
        null_ratio = numeric_like.isna().mean().mean()
        if null_ratio > 0.5:
            warnings.append(
                "More than 50% feature values became NaN after numeric conversion. "
                "Check CSV formatting and decimal delimiters."
            )

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_inference_dataframe(df: pd.DataFrame, expected_features: list[str]) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    missing = [c for c in expected_features if c not in df.columns]
    extra = [c for c in df.columns if c not in expected_features]

    if missing:
        errors.append(f"Missing required feature columns: {missing}")
    if extra:
        warnings.append(f"Extra columns ignored: {extra[:10]}{'...' if len(extra) > 10 else ''}")
    if df.empty:
        errors.append("Inference dataset is empty.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_new_training_batch(
    base_df: pd.DataFrame, new_df: pd.DataFrame, target_column: str
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    if new_df.empty:
        errors.append("New batch is empty.")
        return ValidationResult(False, errors, warnings)

    base_cols = set(base_df.columns.tolist())
    new_cols = set(new_df.columns.tolist())
    missing_cols = sorted(base_cols - new_cols)
    extra_cols = sorted(new_cols - base_cols)

    if missing_cols:
        errors.append(f"New batch missing required columns: {missing_cols[:15]}{'...' if len(missing_cols) > 15 else ''}")
    if extra_cols:
        warnings.append(f"New batch has extra columns (ignored on merge): {extra_cols[:15]}{'...' if len(extra_cols) > 15 else ''}")

    if target_column not in new_df.columns:
        errors.append(f"Target column '{target_column}' not found in new batch.")
        return ValidationResult(False, errors, warnings)

    if new_df[target_column].isna().mean() > 0.05:
        warnings.append("More than 5% target labels are missing in new batch.")

    shared_cols = [c for c in base_df.columns if c in new_df.columns and c != target_column]
    if shared_cols:
        numeric_new = new_df[shared_cols].apply(pd.to_numeric, errors="coerce")
        null_ratio = float(numeric_new.isna().mean().mean())
        if null_ratio > 0.4:
            warnings.append(
                "More than 40% feature values became NaN after numeric conversion in new batch."
            )

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)
