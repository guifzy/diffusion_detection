"""Small .env-style runtime configuration helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env_file(path: Path | None = None) -> None:
    """Load simple KEY=VALUE entries without replacing exported values."""
    path = path or PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file()


def env_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    if value in {"1", "true", "yes", "sim"}:
        return True
    if value in {"0", "false", "no", "nao", "não"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


def runtime_settings(feature_workers: int, opencv_threads_per_worker: int, resume_feature_extraction: bool) -> dict[str, int | bool]:
    return {
        "feature_workers": env_int("FEATURE_WORKERS", feature_workers),
        "opencv_threads_per_worker": env_int("OPENCV_THREADS_PER_WORKER", opencv_threads_per_worker),
        "resume_feature_extraction": env_bool("RESUME_FEATURE_EXTRACTION", resume_feature_extraction),
    }


def config_fingerprint(values: dict) -> str:
    serialized = json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
