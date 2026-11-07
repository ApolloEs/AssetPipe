"""The model judge at both gates (decision 0012). build_judge is the one place it is chosen."""

from __future__ import annotations

from assetpipe.config import Settings
from assetpipe.judge.core import Judge
from assetpipe.llm.backends import api_key, build_backend
from assetpipe.llm.config import JUDGE_ROLES, load_models


def gate_modes(settings: Settings) -> tuple[str, ...]:
    """The gate modes a new job may choose: manual always; suggest when both
    judges' models have their keys; auto when, besides, you switched auto on
    for a judge role in models.yaml (a gate whose judge has it off waits for
    a person even in auto)."""
    models = load_models()
    if not all(api_key(models.role(role)[1], settings.llm_keys)[0] for role in JUDGE_ROLES):
        return ("manual",)
    if any(models.roles[role].auto for role in JUDGE_ROLES):
        return ("manual", "suggest", "auto")
    return ("manual", "suggest")


def default_gate_mode(settings: Settings) -> str:
    """GATE_MODE when the judges can offer it, otherwise manual."""
    return settings.gate_mode if settings.gate_mode in gate_modes(settings) else "manual"


def build_judge(role: str, settings: Settings, model: str | None = None) -> Judge | None:
    """The role's judge, or None when its model's key is not configured (the gates then stay manual).

    model overrides the role's own model key: the eval compares models on one prompt.
    """
    models = load_models()
    spec_role, spec = models.role(role, model)
    # One retry: a paid GPU may be waiting on the answer
    backend = build_backend(spec, settings.llm_keys, max_retries=1)
    if backend is None:
        return None
    return Judge(backend, spec_role.prompt_text, models.version(role, model), settings.storage_dir)
