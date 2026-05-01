from pathlib import Path
import re

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_EXPORTS_DIR = ROOT_DIR / "model_exports"
LOGS_DIR = DATA_DIR / "logs"
AUTH_DIR = DATA_DIR / "auth"

AUTH_USERS_FILE = AUTH_DIR / "users.json"


def sanitize_user_id(user_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(user_id).strip())
    return safe or "user"


def get_user_data_dir(user_id: str) -> Path:
    return DATA_DIR / "users" / sanitize_user_id(user_id)


def get_user_registry_dir(user_id: str) -> Path:
    return get_user_data_dir(user_id) / "registry"


def get_user_uploads_dir(user_id: str) -> Path:
    return get_user_data_dir(user_id) / "uploads"


def get_user_registry_file(user_id: str) -> Path:
    return get_user_registry_dir(user_id) / "datasets.json"


def get_user_artifacts_dir(user_id: str) -> Path:
    return ARTIFACTS_DIR / sanitize_user_id(user_id)


def get_user_model_exports_dir(user_id: str) -> Path:
    return MODEL_EXPORTS_DIR / sanitize_user_id(user_id)


def get_user_logs_dir(user_id: str) -> Path:
    return LOGS_DIR / sanitize_user_id(user_id)


def get_user_inference_log_file(user_id: str) -> Path:
    return get_user_logs_dir(user_id) / "inference_runs.jsonl"


def ensure_directories() -> None:
    for folder in [DATA_DIR, ARTIFACTS_DIR, MODEL_EXPORTS_DIR, LOGS_DIR, AUTH_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    if not AUTH_USERS_FILE.exists():
        AUTH_USERS_FILE.write_text("[]", encoding="utf-8")


def ensure_user_directories(user_id: str) -> None:
    ensure_directories()
    for folder in [
        get_user_registry_dir(user_id),
        get_user_uploads_dir(user_id),
        get_user_artifacts_dir(user_id),
        get_user_model_exports_dir(user_id),
        get_user_logs_dir(user_id),
    ]:
        folder.mkdir(parents=True, exist_ok=True)

