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

from assetpipe.generation import TRELLIS_PIPELINE_TYPES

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
    # Every *_API_KEY variable, for the models models.yaml names (api_key_env)
    llm_keys: Mapping[str, str] = field(default_factory=dict, repr=False)
    # The model judge at both gates (decision 0012). A new job's gate mode when
    # it names none: manual (a person decides), suggest or auto. A mode the
    # judges cannot offer (no key, auto not switched on) falls back to manual.
    gate_mode: str = "manual"
    # How often the judge may regenerate (or edit) at one gate on its own,
    # in auto mode, before the gate waits for a person
    judge_max_regenerates: int = 1

    # Real generation on a rented GPU (gpu/, decision 0004). Without a URL only
    # the fixture provider exists.
    gpu_url: str | None = None
    # TRELLIS.2's resolution when neither the job nor its profile names one
    # (generation.py). Both profiles name "512" (decision 0010).
    trellis_pipeline_type: str = "512"
    # What generated assets ship under (F1), as an SPDX identifier. The
    # generators allow commercial output; this is the owner's choice.
    generated_output_licence: str = "LicenseRef-Proprietary"

    # Which tasks a worker claims: "general" takes everything but a GPU
    # provider's concept and mesh tasks, "gpu" takes only those, while the GPU
    # answers ready (decision 0007).
    worker_role: str = "general"
    # Signs the web app's session cookie (flash messages). Without one each
    # gunicorn process makes its own, and a redirect can land on the other.
    secret_key: str | None = field(default=None, repr=False)

    # Renting on demand (gpu-manager, decision 0007). The web app reaches the
    # manager at gpu_manager_url; without one the GPU panel is hidden.
    gpu_manager_url: str | None = None
    vast_api_key: str | None = field(default=None, repr=False)
    hf_token: str | None = field(default=None, repr=False)
    gpu_image: str | None = None
    vast_ssh_key: Path = Path.home() / ".ssh" / "vast_ed25519"
    # Rent once this many prompts wait for the GPU; Run now rents at once
    gpu_batch_start: int = 1
    # Release after this long with no GPU task, or with only gates waiting
    gpu_idle_minutes: int = 10
    gpu_gate_grace_minutes: int = 15
    # Optional, unset by default: no limit is written in code
    gpu_batch_max_wait_minutes: int | None = None
    gpu_max_dph: float | None = None
    gpu_daily_budget_usd: float | None = None
    gpu_max_session_hours: float | None = None


WORKER_ROLES = ("general", "gpu")
GATE_MODES = ("manual", "suggest", "auto")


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

    def optional_number(name: str, kind: type = float) -> float | int | None:
        """Unset means no value (no limit); set, it must be a positive number."""
        raw = env.get(name, "").strip()
        if not raw:
            return None
        try:
            value = kind(raw)
        except ValueError:
            errors.append(f"{name} must be a number, got {raw!r}")
            return None
        if value <= 0:
            errors.append(f"{name} must be positive, or unset for no limit")
            return None
        return value

    def text_or_none(name: str) -> str | None:
        return env.get(name, "").strip() or None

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
        llm_keys={name: value.strip() for name, value in env.items()
                  if name.endswith("_API_KEY") and value.strip()},
        gate_mode=text_or_none("GATE_MODE") or "manual",
        judge_max_regenerates=integer("JUDGE_MAX_REGENERATES", 1),
        gpu_url=env.get("GPU_URL", "").strip().rstrip("/") or None,
        trellis_pipeline_type=env.get("TRELLIS_PIPELINE_TYPE", "").strip() or "512",
        generated_output_licence=(
            env.get("GENERATED_OUTPUT_LICENCE", "").strip() or "LicenseRef-Proprietary"
        ),
        worker_role=env.get("WORKER_ROLE", "").strip() or "general",
        secret_key=text_or_none("SECRET_KEY"),
        gpu_manager_url=(text_or_none("GPU_MANAGER_URL") or "").rstrip("/") or None,
        vast_api_key=text_or_none("VAST_API_KEY"),
        hf_token=text_or_none("HF_TOKEN"),
        gpu_image=text_or_none("GPU_IMAGE"),
        vast_ssh_key=path("VAST_SSH_KEY", Path.home() / ".ssh" / "vast_ed25519"),
        gpu_batch_start=integer("GPU_BATCH_START", 1),
        gpu_idle_minutes=integer("GPU_IDLE_MINUTES", 10),
        gpu_gate_grace_minutes=integer("GPU_GATE_GRACE_MINUTES", 15),
        gpu_batch_max_wait_minutes=optional_number("GPU_BATCH_MAX_WAIT_MINUTES", int),
        gpu_max_dph=optional_number("GPU_MAX_DPH"),
        gpu_daily_budget_usd=optional_number("GPU_DAILY_BUDGET_USD"),
        gpu_max_session_hours=optional_number("GPU_MAX_SESSION_HOURS"),
    )

    if settings.gate_mode not in GATE_MODES:
        errors.append(f"GATE_MODE must be one of {', '.join(GATE_MODES)}, got {settings.gate_mode!r}")
    if settings.judge_max_regenerates < 0:
        errors.append("JUDGE_MAX_REGENERATES must be 0 or more")
    if settings.worker_role not in WORKER_ROLES:
        errors.append(f"WORKER_ROLE must be one of {', '.join(WORKER_ROLES)}, got {settings.worker_role!r}")
    if settings.worker_role == "gpu" and not settings.gpu_url:
        errors.append("WORKER_ROLE=gpu needs GPU_URL: the GPU worker only runs a GPU provider's tasks")
    for name in ("GPU_BATCH_START", "GPU_IDLE_MINUTES", "GPU_GATE_GRACE_MINUTES"):
        if getattr(settings, name.lower()) < 1:
            errors.append(f"{name} must be at least 1")

    if settings.trellis_pipeline_type not in TRELLIS_PIPELINE_TYPES:
        errors.append(
            f"TRELLIS_PIPELINE_TYPE must be one of {', '.join(TRELLIS_PIPELINE_TYPES)}, "
            f"got {settings.trellis_pipeline_type!r}"
        )
    if any(c.isspace() for c in settings.generated_output_licence):
        errors.append("GENERATED_OUTPUT_LICENCE must be an SPDX identifier, without spaces")
    if settings.gpu_url and not settings.gpu_url.startswith(("http://", "https://")):
        errors.append(f"GPU_URL must start with http:// or https://, got {settings.gpu_url!r}")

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