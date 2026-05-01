import json
from datetime import datetime
from pathlib import Path
from typing import Any
import re

import joblib
import pandas as pd

from .config import ensure_user_directories, get_user_artifacts_dir, get_user_registry_file, get_user_uploads_dir


def _normalize_entries(entries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    changed = False
    base_version_counters: dict[str, int] = {}
    normalized: list[dict[str, Any]] = []

    for idx, e in enumerate(entries, start=1):
        row = dict(e)
        base_name = row.get("base_name", row.get("name", "dataset"))
        row["base_name"] = base_name

        if "version" not in row:
            base_version_counters[base_name] = base_version_counters.get(base_name, 0) + 1
            row["version"] = base_version_counters[base_name]
            changed = True
        else:
            row["version"] = int(row["version"])
            base_version_counters[base_name] = max(base_version_counters.get(base_name, 0), row["version"])

        if "dataset_id" not in row or not str(row["dataset_id"]).strip():
            row["dataset_id"] = f"DS-{idx:05d}"
            changed = True

        desired_display = f"{base_name} v{int(row['version']):03d}"
        if row.get("display_name") != desired_display:
            row["display_name"] = desired_display
            changed = True

        normalized.append(row)

    return normalized, changed


def _load_registry(user_id: str) -> list[dict[str, Any]]:
    ensure_user_directories(user_id)
    registry_file = get_user_registry_file(user_id)
    if not registry_file.exists():
        return []
    entries: list[dict[str, Any]] = json.loads(registry_file.read_text(encoding="utf-8"))
    normalized, changed = _normalize_entries(entries)
    if changed:
        registry_file.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
    return normalized


def _save_registry(entries: list[dict[str, Any]], user_id: str) -> None:
    ensure_user_directories(user_id)
    registry_file = get_user_registry_file(user_id)
    registry_file.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def list_datasets(user_id: str) -> list[dict[str, Any]]:
    entries = _load_registry(user_id)
    entries.sort(key=lambda e: e.get("registered_at", ""), reverse=True)
    return entries


def register_dataset(name: str, source_filename: str, dataframe: pd.DataFrame, user_id: str) -> dict[str, Any]:
    ensure_user_directories(user_id)
    uploads_dir = get_user_uploads_dir(user_id)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    entries = _load_registry(user_id)

    existing_versions: list[int] = []
    for e in entries:
        if e.get("base_name", e.get("name")) == name:
            existing_versions.append(int(e.get("version", 1)))
    version = (max(existing_versions) + 1) if existing_versions else 1

    existing_ids = [str(e.get("dataset_id", "")) for e in entries]
    seq = len(entries) + 1
    dataset_id = f"DS-{seq:05d}"
    while dataset_id in existing_ids:
        seq += 1
        dataset_id = f"DS-{seq:05d}"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stored_filename = f"{safe_name}__v{version:03d}__{timestamp}.csv"
    stored_path = uploads_dir / stored_filename
    dataframe.to_csv(stored_path, index=False)

    entry = {
        "dataset_id": dataset_id,
        "name": name,
        "base_name": name,
        "version": version,
        "display_name": f"{name} v{version:03d}",
        "file_path": str(stored_path),
        "source_filename": source_filename,
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "registered_at": datetime.now().isoformat(timespec="seconds"),
    }
    entries.append(entry)
    _save_registry(entries, user_id)
    return entry


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _sync_artifact_dataset_references(
    old_display_name: str,
    new_display_name: str,
    dataset_id: str,
    user_id: str,
) -> int:
    ensure_user_directories(user_id)
    artifacts_dir = get_user_artifacts_dir(user_id)
    updated = 0

    for artifact_path in artifacts_dir.glob("*.pkl"):
        try:
            artifact = joblib.load(artifact_path)
        except Exception:
            continue

        current_name = str(artifact.get("dataset_name", ""))
        current_id = str(artifact.get("dataset_id", "")).strip()
        should_update = False

        if current_id == dataset_id:
            should_update = True
        elif current_name == old_display_name:
            should_update = True

        if not should_update:
            continue

        artifact["dataset_name"] = new_display_name
        artifact["dataset_id"] = dataset_id
        try:
            joblib.dump(artifact, artifact_path)
            updated += 1
        except Exception:
            continue

    return updated


def sync_artifact_dataset_label(
    from_label: str,
    to_label: str,
    dataset_id: str | None,
    user_id: str,
) -> tuple[bool, str]:
    from_clean = str(from_label).strip()
    to_clean = str(to_label).strip()
    if not from_clean or not to_clean:
        return False, "Both source and target labels are required."

    ensure_user_directories(user_id)
    artifacts_dir = get_user_artifacts_dir(user_id)
    target_id = str(dataset_id).strip() if dataset_id else ""
    updated = 0
    scanned = 0

    for artifact_path in artifacts_dir.glob("*.pkl"):
        scanned += 1
        try:
            artifact = joblib.load(artifact_path)
        except Exception:
            continue

        if str(artifact.get("dataset_name", "")).strip() != from_clean:
            continue

        artifact["dataset_name"] = to_clean
        if target_id:
            artifact["dataset_id"] = target_id
        try:
            joblib.dump(artifact, artifact_path)
            updated += 1
        except Exception:
            continue

    return True, f"Scanned {scanned} artifacts. Updated {updated} artifacts."


def rename_dataset(dataset_id: str, new_name: str, user_id: str) -> tuple[bool, str]:
    clean_name = str(new_name).strip()
    if not clean_name:
        return False, "Dataset name cannot be empty."

    entries = _load_registry(user_id)
    target = next((e for e in entries if str(e.get("dataset_id")) == str(dataset_id)), None)
    if target is None:
        return False, "Dataset not found."

    version = int(target.get("version", 1))
    old_display_name = str(target.get("display_name", f"{target.get('base_name', target.get('name', 'dataset'))} v{version:03d}"))
    ds_id = str(target.get("dataset_id", "")).strip()

    target["name"] = clean_name
    target["base_name"] = clean_name
    new_display_name = f"{clean_name} v{version:03d}"
    target["display_name"] = new_display_name
    _save_registry(entries, user_id)

    updated_artifacts = 0
    if ds_id:
        updated_artifacts = _sync_artifact_dataset_references(
            old_display_name=old_display_name,
            new_display_name=new_display_name,
            dataset_id=ds_id,
            user_id=user_id,
        )
    msg = f"Dataset renamed to '{clean_name}'."
    if updated_artifacts > 0:
        msg += f" Updated {updated_artifacts} linked model artifacts."
    return True, msg


def delete_dataset(dataset_id: str, user_id: str) -> tuple[bool, str]:
    entries = _load_registry(user_id)
    idx = next((i for i, e in enumerate(entries) if str(e.get("dataset_id")) == str(dataset_id)), None)
    if idx is None:
        return False, "Dataset not found."

    target = entries[idx]
    path = Path(str(target.get("file_path", "")))
    entries.pop(idx)
    _save_registry(entries, user_id)

    if path.exists():
        try:
            path.unlink()
        except Exception:
            pass
    return True, f"Deleted dataset: {target.get('dataset_id', 'unknown')}"
