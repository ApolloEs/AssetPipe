"""Application Settings

This is the only module that reads env variables. Everything else calls 'getSettings()'
and is read only
"""

from __future__ import annotations

import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# src/assetpipe/config.py project root is 2 levels above package
PROJECT_ROOT = Path(__file__).resolve().parents[2]

class ConfigError(RuntimeError):
    """The environment is missing values or holds inconsistent ones."""

@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)

    # Queue timing. A worker must renew its lease every heartbeat_seconds
    # A lease not renewed within lease_seconds is considered abandoned.
    lease_seconds: int
    heartbeat_seconds: int
    # How often expired leases are reclaimed. defaults to half the lease
    sweep_seconds: int

    storage_dir: Path
    fixtures_dir: Path
    profiles_dir: Path

    # External tools. Plain names, are resolved on PATH by subprocess
    blender_bin: str
    gltfpack_bin: str
    gltf_validator_bin: str

    worker_id: str

    # The mode and profile classifier. With a key it asks Claude, without one
    # it matches profile keywords offline. Optional: the pipeline never needs it.
    anthropic_api_key: str | None = field(default=None, repr=False)
    classifier_model: str = "claude-haiku-5-5"

def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    """Build Settings from mapping. Collects every problem then raises once."""
    errors: list[str] = []

    def required(name: str) -> str:
        value = env.get(name, "").strip()
        if not value:
            errors.append(f"{name} is required")
        return value

    def integer(name: str, default: int) -> int:
        raw = env.get(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return int(raw)
        except ValueError:
            errors.append(f"{name} must be an integer, got {raw!r}")
            return default

    def path(name: str, default: Path) -> Path:
        raw =env.get(name, "").strip()
        return Path(raw).resolve() if raw else default

    lease_seconds = integer("LEASE_SECONDS", 60)

    settings = Settings(
        database_url=required("DATABASE_URL"),
        lease_seconds=lease_seconds,
        heartbeat_seconds=integer("HEARTBEAT_SECONDS", 15),
        sweep_seconds=integer("SWEEP_SECONDS", max(1, lease_seconds // 2)),
        storage_dir=path("STORAGE_DIR", PROJECT_ROOT / "storage"),
        fixtures_dir=path("FIXTURES_DIR", PROJECT_ROOT / "fixtures"),
        profiles_dir=path("PROFILES_DIR", PROJECT_ROOT / "profiles"),
        blender_bin=env.get("BLENDER_BIN", "blender"),
        gltfpack_bin=env.get("GLTFPACK_BIN", "gltfpack"),
        gltf_validator_bin=env.get("GLTF_VALIDATOR_BIN", "gltf_validator"),
        worker_id=env.get("WORKER_ID") or f"{socket.gethostname()}-{os.getpid()}",
        anthropic_api_key=env.get("ANTHROPIC_API_KEY", "").strip() or None,
        classifier_model=env.get("CLASSIFIER_MODEL", "").strip() or "claude-haiku-5-5",
    )

    if settings.lease_seconds <= 0:
        errors.append("LEASE_SECONDS must be positive")
    if settings.heartbeat_seconds <= 0:
        errors.append("HEARTBEAT_SECONDS must be positive")
    if settings.sweep_seconds <= 0:
        errors.append("SWEEP_SECONDS must be positive")
    # A dead lease waits at most one sweep interval past expiry to be reclaimed
    if settings.sweep_seconds > settings.lease_seconds:
        errors.append(
            f"SWEEP_SECONDS ({settings.sweep_seconds}) must not exceed "
            f"LEASE_SECONDS ({settings.lease_seconds})"
        )

    # A healthy worker must survive at least two missed heartbeats before its lease expires
    # Otherwise ordinary jitter triggers teh abort rule
    if settings.heartbeat_seconds * 3 > settings.lease_seconds:
        errors.append(
            f"HEARTBEAT_SECONDS ({settings.heartbeat_seconds}) must be at most "
            f"a third of LEASE_SECONDS ({settings.lease_seconds})"
        )

    if errors:
        raise ConfigError("Invalid configuration:\n - " + "\n - ".join(errors))
    return settings

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings for this process, loaded once."""
    return load_settings()