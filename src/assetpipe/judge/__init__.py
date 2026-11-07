"""The model judge at both gates (decision 0012). build_judge is the one place it is chosen."""

from __future__ import annotations

from assetpipe.config import Settings
from assetpipe.judge.core import Judge
from assetpipe.llm.backends import build_backend
from assetpipe.llm.config import load_models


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
