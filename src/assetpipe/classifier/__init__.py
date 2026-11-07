"""The mode and profile classifier. build_classifier is the one place it is chosen."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from assetpipe.classifier.base import Classifier
from assetpipe.classifier.keywords import KeywordClassifier
from assetpipe.config import Settings
from assetpipe.contract.profile import Profile, list_profiles
from assetpipe.llm.backends import build_backend
from assetpipe.llm.config import load_models


def profiles_version(profiles: Sequence[Profile]) -> str:
    """What the classifier is shown of the profiles, as a short hash.

    Both classifiers choose among the profiles: adding one, or editing a
    description or its keywords, changes their answers. Part of the version,
    so agreement before and after is never counted together (decision 0014).
    """
    lines = "\n".join(f"{p.name}: {p.description} [{' '.join(p.keywords)}]" for p in profiles)
    return "profiles@" + hashlib.sha256(lines.encode("utf-8")).hexdigest()[:8]


def build_classifier(settings: Settings) -> Classifier:
    """The classifier role's model when its key is configured, otherwise the offline keyword matcher."""
    from assetpipe.classifier.llm import LlmClassifier

    suffix = profiles_version(list_profiles(settings.profiles_dir))
    models = load_models()
    role, spec = models.role("classifier")
    # One retry: a job waits for the gate anyway, but a dead API should
    # fail fast rather than hold a lease for minutes.
    backend = build_backend(spec, settings.llm_keys, max_retries=1)
    if backend is None:
        return KeywordClassifier(version_suffix=suffix)
    return LlmClassifier(backend, role.prompt_text, f"{models.version('classifier')}+{suffix}")
