"""Settings read from the environment.

COOKIBITS_URL       gateway base URL including /v1, for example
                    https://box.tailnet.ts.net:8480/v1
COOKIBITS_KEY_FILE  file holding this client's gateway key
COOKIBITS_MODEL     served model name (default qwen3.8-27b)
COOKIBITS_CONTEXT   model context window in tokens (default 131072)
COOKIBITS_STATE     directory for the call log and patches
                    (default ~/.local/state/cookibits-delegate)
COOKIBITS_TIMEOUT   seconds one model request may take (default 3600)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    url: str
    key: str
    model: str
    context: int
    state_dir: Path
    timeout: float

    @classmethod
    def from_env(cls) -> "Config":
        url = os.environ.get("COOKIBITS_URL")
        key_file = os.environ.get("COOKIBITS_KEY_FILE")
        if not url or not key_file:
            raise ConfigError("COOKIBITS_URL and COOKIBITS_KEY_FILE must be set")
        key = Path(key_file).expanduser().read_text().strip()
        if not key:
            raise ConfigError(f"{key_file} is empty")
        state = os.environ.get("COOKIBITS_STATE", "~/.local/state/cookibits-delegate")
        return cls(
            url=url.rstrip("/"),
            key=key,
            model=os.environ.get("COOKIBITS_MODEL", "qwen3.8-27b"),
            context=int(os.environ.get("COOKIBITS_CONTEXT", "131072")),
            state_dir=Path(state).expanduser(),
            timeout=float(os.environ.get("COOKIBITS_TIMEOUT", "3600")),
        )
