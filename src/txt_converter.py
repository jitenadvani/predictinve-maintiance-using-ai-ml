from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import pandas as pd


def normalize_time(raw_time: str) -> str:
    clean = str(raw_time).strip()
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(clean, fmt).strftime("%d/%m/%Y %H:%M:%S")
        except ValueError:
            continue
    return clean


def parse_vibration_text(text: str) -> pd.DataFrame:
    """Parse raw vibration TXT blocks and return 19-parameter rows.

    Output schema per row:
    - `Time`
    - `Parameter-1` = RMS
    - `Parameter-2` = PP
    - `Parameter-3` = Kurtosis
    - `Parameter-4..19` = F1/M1 ... F8/M8
    """
    rows: list[dict[str, Any]] = []
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    i = 0

    time_re = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}:\d{2}(\s+(AM|PM))?$", re.IGNORECASE)
    peak_re = re.compile(r"Peak\s+(\d+)\s+Freq\s+([-\d.]+)\s+Mag\s+([-\d.]+)", re.IGNORECASE)

    while i < len(lines):
        if not time_re.match(lines[i]):
            i += 1
            continue

        normalized_time = normalize_time(lines[i])
        i += 1

        for axis in ["X", "Y", "Z"]:
            while i < len(lines) and f"{axis} Axis" not in lines[i]:
                if time_re.match(lines[i]):
                    break
                i += 1
            if i >= len(lines) or time_re.match(lines[i]):
                continue
            i += 1

            rms_val = pd.NA
            pp_val = pd.NA
            kurt_val = pd.NA
            peaks: dict[int, tuple[Any, Any]] = {}

            while i < len(lines) and not lines[i].endswith("Axis:") and not time_re.match(lines[i]):
                current = lines[i]
                if current.startswith("RMS"):
                    parts = current.split()
                    if len(parts) >= 2:
                        try:
                            rms_val = float(parts[1])
                        except ValueError:
                            pass
                elif current.startswith("PP"):
                    parts = current.split()
                    if len(parts) >= 2:
                        try:
                            pp_val = float(parts[1])
                        except ValueError:
                            pass
                elif current.startswith("Kurtosis"):
                    parts = current.split()
                    if len(parts) >= 2:
                        try:
                            kurt_val = float(parts[1])
                        except ValueError:
                            pass
                else:
                    match = peak_re.match(current)
                    if match:
                        peak_no = int(match.group(1))
                        try:
                            freq_val = float(match.group(2))
                        except ValueError:
                            freq_val = pd.NA
                        try:
                            mag_val = float(match.group(3))
                        except ValueError:
                            mag_val = pd.NA
                        peaks[peak_no] = (freq_val, mag_val)
                i += 1

            row: dict[str, Any] = {
                "Time": normalized_time,
                "Parameter-1": rms_val,
                "Parameter-2": pp_val,
                "Parameter-3": kurt_val,
            }
            for peak_no in range(1, 9):
                freq, mag = peaks.get(peak_no, (pd.NA, pd.NA))
                base_idx = 4 + (peak_no - 1) * 2
                row[f"Parameter-{base_idx}"] = freq
                row[f"Parameter-{base_idx + 1}"] = mag
            rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Time"] + [f"Parameter-{i}" for i in range(1, 20)])


def reorder_columns_19(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder DataFrame columns to: Time, Parameter-1 through Parameter-19"""
    cols = ["Time"] + [f"Parameter-{i}" for i in range(1, 20)]
    
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            out[col] = pd.NA
    return out[cols]


def to_datetime_series(time_values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(time_values, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    if parsed.notna().any():
        return parsed
    return pd.to_datetime(time_values, errors="coerce", dayfirst=True)


def filter_time_window(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    out = df.copy()
    out["_time_dt"] = to_datetime_series(out["Time"])
    out = out[(out["_time_dt"] >= start) & (out["_time_dt"] <= end)].copy()
    out = out.drop(columns=["_time_dt"])
    return out
