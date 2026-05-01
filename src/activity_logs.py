from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .config import ensure_user_directories, get_user_logs_dir

ACTIVITY_LOG_FILE_NAME = "activity_logs.jsonl"


def get_activity_log_file(user_id: str) -> Path:
    ensure_user_directories(user_id)
    return get_user_logs_dir(user_id) / ACTIVITY_LOG_FILE_NAME


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def append_activity_log(
    user_id: str,
    category: str,
    action: str,
    summary: str,
    *,
    status: str = "success",
    session_id: str | None = None,
    target_type: str | None = None,
    target_name: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    row = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "user_id": str(user_id),
        "session_id": str(session_id or ""),
        "category": str(category or "general"),
        "action": str(action or "event"),
        "status": str(status or "success"),
        "summary": str(summary or "").strip(),
        "target_type": str(target_type or ""),
        "target_name": str(target_name or ""),
        "details": _json_safe(details or {}),
    }
    log_file = get_activity_log_file(user_id)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_activity_logs(user_id: str) -> pd.DataFrame:
    log_file = get_activity_log_file(user_id)
    if not log_file.exists():
        return pd.DataFrame(
            columns=[
                "created_at",
                "user_id",
                "session_id",
                "category",
                "action",
                "status",
                "summary",
                "target_type",
                "target_name",
                "details",
            ]
        )

    rows: list[dict[str, Any]] = []
    with log_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "created_at",
                "user_id",
                "session_id",
                "category",
                "action",
                "status",
                "summary",
                "target_type",
                "target_name",
                "details",
            ]
        )
    for col in ["created_at", "user_id", "session_id", "category", "action", "status", "summary", "target_type", "target_name"]:
        if col not in df.columns:
            df[col] = ""
    if "details" not in df.columns:
        df["details"] = [{} for _ in range(len(df))]
    df["created_at_dt"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.sort_values(by="created_at_dt", ascending=False, na_position="last").reset_index(drop=True)
    return df


def short_log_view(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["created_at", "category", "action", "status", "summary", "target_type", "target_name"])
    cols = ["created_at", "category", "action", "status", "summary", "target_type", "target_name"]
    out = df.copy()
    return out[[c for c in cols if c in out.columns]].reset_index(drop=True)


def detailed_log_view(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "created_at",
                "session_id",
                "category",
                "action",
                "status",
                "summary",
                "target_type",
                "target_name",
                "details_json",
            ]
        )
    out = df.copy()
    out["details_json"] = out["details"].apply(
        lambda d: json.dumps(d if isinstance(d, dict) else {"value": d}, ensure_ascii=True, indent=2)
    )
    cols = [
        "created_at",
        "session_id",
        "category",
        "action",
        "status",
        "summary",
        "target_type",
        "target_name",
        "details_json",
    ]
    return out[[c for c in cols if c in out.columns]].reset_index(drop=True)
