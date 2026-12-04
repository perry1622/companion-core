"""Lightweight runtime configuration loader (stdlib-only, zero dependencies)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "deepseekv4flash1017"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"


def _repo_root() -> Path:
    # src/companion_core/config.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[2]


def load_dotenv(path: str | Path | None = None) -> None:
    """Minimal .env loader that never overwrites already-set environment variables."""
    env_path = Path(path) if path else (_repo_root() / ".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class RuntimeSettings:
    """Settings for the emotion classifier API provider and latency controls."""

    provider: str = "auto"  # auto | api | local
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    reply_model: str = ""  # Empty means reuse `model`
    api_key: str = ""
    timeout: float = 10.0
    ultra_fast: bool = True
    use_json_mode: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)
    clusters_path: Path = field(default_factory=lambda: _repo_root() / "configs" / "default_clusters.json")

    @property
    def effective_reply_model(self) -> str:
        return self.reply_model.strip() or self.model

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key.strip())

    @property
    def effective_provider(self) -> str:
        if self.provider == "local":
            return "local"
        if self.provider == "api":
            return "api"
        return "api" if self.has_api_key else "local"

    def public_dict(self) -> dict[str, Any]:
        """Safe representation without exposing raw API keys."""
        return {
            "provider": self.provider,
            "effective_provider": self.effective_provider,
            "base_url": self.base_url,
            "model": self.model,
            "reply_model": self.effective_reply_model,
            "has_api_key": self.has_api_key,
            "timeout": self.timeout,
            "ultra_fast": self.ultra_fast,
            "use_json_mode": self.use_json_mode,
            "extra_body": self.extra_body,
        }

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> RuntimeSettings:
        load_dotenv(env_file)
        api_key = (
            os.getenv("COMPANION_LLM_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        raw_extra = os.getenv("COMPANION_EXTRA_BODY", "").strip()
        extra_body: dict[str, Any] = {}
        if raw_extra:
            try:
                parsed = json.loads(raw_extra)
                if isinstance(parsed, dict):
                    extra_body = parsed
            except json.JSONDecodeError:
                extra_body = {}

        clusters_env = os.getenv("COMPANION_CLUSTERS_PATH", "").strip()
        if clusters_env:
            cpath = Path(clusters_env)
            if not cpath.is_absolute():
                cpath = _repo_root() / cpath
        else:
            cpath = _repo_root() / "configs" / "default_clusters.json"

        return cls(
            provider=os.getenv("COMPANION_LLM_PROVIDER", "auto").strip().lower() or "auto",
            base_url=os.getenv("COMPANION_LLM_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
            model=os.getenv("COMPANION_LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            reply_model=os.getenv("COMPANION_REPLY_MODEL", "").strip(),
            api_key=api_key.strip(),
            timeout=float(os.getenv("COMPANION_LLM_TIMEOUT", "10.0")),
            ultra_fast=_parse_bool(os.getenv("COMPANION_ULTRA_FAST"), True),
            use_json_mode=_parse_bool(os.getenv("COMPANION_USE_JSON_MODE"), True),
            extra_body=extra_body,
            clusters_path=cpath,
        )
