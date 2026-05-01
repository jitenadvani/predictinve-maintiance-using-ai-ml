from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import AUTH_USERS_FILE, ROOT_DIR, ensure_directories, ensure_user_directories, sanitize_user_id
from .storage import register_dataset

SIGNUP_ACCESS_CODE = "Pumpdata@123"
RESET_ACCESS_CODE = "321@Datapump"
DEFAULT_DATASET_PATH = ROOT_DIR / "Vibration_19param_Default.csv"


def _load_users() -> list[dict]:
    ensure_directories()
    if not AUTH_USERS_FILE.exists():
        return []
    return json.loads(AUTH_USERS_FILE.read_text(encoding="utf-8"))


def _save_users(users: list[dict]) -> None:
    ensure_directories()
    AUTH_USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


def _hash_password(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120000)
    return digest.hex()


def _register_default_dataset(user_id: str) -> bool:
    """Register the default 19-parameter dataset for a new user."""
    try:
        if not DEFAULT_DATASET_PATH.exists():
            return False
        df = pd.read_csv(DEFAULT_DATASET_PATH)
        ensure_user_directories(user_id)
        register_dataset(
            name="Vibration_19param_Default",
            source_filename="Vibration_19param_Default.csv",
            dataframe=df,
            user_id=user_id,
        )
        return True
    except Exception:
        return False


def signup_user(name: str, login_id: str, password: str, access_code: str) -> tuple[bool, str]:
    if access_code != SIGNUP_ACCESS_CODE:
        return False, "Invalid signup access code."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    clean_login = sanitize_user_id(login_id)
    users = _load_users()
    if any(u["login_id"] == clean_login for u in users):
        return False, "Login ID already exists."

    salt = secrets.token_hex(16)
    users.append(
        {
            "name": name.strip(),
            "login_id": clean_login,
            "password_hash": _hash_password(password, salt),
            "salt": salt,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    _save_users(users)
    
    # Register default dataset for new user
    _register_default_dataset(clean_login)
    
    return True, "Signup successful."


def authenticate_user(login_id: str, password: str) -> tuple[bool, dict | None, str]:
    clean_login = sanitize_user_id(login_id)
    users = _load_users()
    user = next((u for u in users if u["login_id"] == clean_login), None)
    if user is None:
        return False, None, "User not found."
    if _hash_password(password, user["salt"]) != user["password_hash"]:
        return False, None, "Invalid password."
    return True, user, "Login successful."


def verify_user_password(login_id: str, password: str) -> tuple[bool, str]:
    clean_login = sanitize_user_id(login_id)
    users = _load_users()
    user = next((u for u in users if u["login_id"] == clean_login), None)
    if user is None:
        return False, "User not found."
    if _hash_password(password, user["salt"]) != user["password_hash"]:
        return False, "Invalid password."
    return True, "Password verified."


def reset_password(login_id: str, access_code: str, new_password: str) -> tuple[bool, str]:
    if access_code != RESET_ACCESS_CODE:
        return False, "Invalid password reset access code."
    if len(new_password) < 6:
        return False, "New password must be at least 6 characters."

    clean_login = sanitize_user_id(login_id)
    users = _load_users()
    for user in users:
        if user["login_id"] == clean_login:
            salt = secrets.token_hex(16)
            user["salt"] = salt
            user["password_hash"] = _hash_password(new_password, salt)
            user["password_updated_at"] = datetime.now().isoformat(timespec="seconds")
            _save_users(users)
            return True, "Password updated successfully."
    return False, "User not found."
