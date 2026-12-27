from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(env_path: Path | None = None) -> Path | None:
    """Load KEY=VALUE pairs from .env into os.environ without overriding existing vars."""
    path = env_path or _find_dotenv()
    if path is None or not path.is_file():
        return None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]

        if key and key not in os.environ:
            os.environ[key] = value

    return path


def _find_dotenv() -> Path | None:
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        env_file = candidate / ".env"
        if env_file.is_file():
            return env_file
    return None


def get_signing_key() -> bytes:
    load_dotenv()
    secret = os.environ.get("GATEWAY_SIGNING_KEY", "").strip()
    if not secret:
        raise RuntimeError("GATEWAY_SIGNING_KEY is missing. Set it in .env or the environment.")
    return secret.encode("utf-8")


def ensure_gemini_api_key() -> str:
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set it in .env or the environment.")
    return key