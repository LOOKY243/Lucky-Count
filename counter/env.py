"""Minimal .env loader.

Deliberately not a dependency: the file format we need is KEY=VALUE, and
pulling in a package to parse that is not worth it. Values already present in
the real environment win, so an exported variable always beats the file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

APP_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = APP_DIR / ".env"

# Keys the app looks for, in the order it prefers them.
API_KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def load_dotenv(path: Path = ENV_PATH, override: bool = False) -> Dict[str, str]:
    """Read ``path`` into ``os.environ``. Returns what the file defined."""
    loaded: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return loaded

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        quoted = len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'"
        if not quoted and " #" in value:
            value = value.split(" #", 1)[0].rstrip()   # trailing comment
        value = _strip_quotes(value)
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def api_key_from_env() -> str:
    for name in API_KEY_NAMES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def describe_key_source(configured: str = "",
                        dotenv_keys: Optional[Dict[str, str]] = None) -> str:
    """Where the key in use came from, for the diagnostic to report."""
    if configured:
        return "the API key box in Setup"
    dotenv_keys = dotenv_keys or {}
    for name in API_KEY_NAMES:
        if os.environ.get(name):
            if name in dotenv_keys:
                return f"{name} in the .env file"
            return f"the {name} environment variable"
    return "nowhere — no key is set"
