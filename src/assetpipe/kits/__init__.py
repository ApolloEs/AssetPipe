"""Kit mode: one prompt, many parts. build_planner is the one place the planner is chosen."""

from __future__ import annotations

from assetpipe.config import Settings
from assetpipe.kits.planner import KitPlanner
from assetpipe.llm.backends import build_backend
from assetpipe.llm.config import load_models


def build_planner(settings: Settings) -> KitPlanner | None:
    """The role's planner, or None when its model's key is not configured: the plan
    gate then opens with one row, for a person to fill in."""
    models = load_models()
    role, spec = models.role("kit_planner")
    backend = build_backend(spec, settings.llm_keys, max_retries=1)
    if backend is None:
        return None
    return KitPlanner(backend, role.prompt_text, models.version("kit_planner"))
