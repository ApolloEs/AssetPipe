"""The mode and profile classifier. build_classifier is the one place it is chosen."""

from __future__ import annotations

from assetpipe.classifier.base import Classifier
from assetpipe.classifier.keywords import KeywordClassifier
from assetpipe.config import Settings
from assetpipe.llm.backends import build_backend
from assetpipe.llm.config import load_models


def build_classifier(settings: Settings) -> Classifier:
    """The classifier role's model when its key is configured, otherwise the offline keyword matcher."""
    from assetpipe.classifier.llm import LlmClassifier

    models = load_models()
    role, spec = models.role("classifier")
    # One retry: a job waits for the gate anyway, but a dead API should
    # fail fast rather than hold a lease for minutes.
    backend = build_backend(spec, settings.llm_keys, max_retries=1)
    if backend is None:
        return KeywordClassifier()
    return LlmClassifier(backend, role.prompt_text, models.version("classifier"))
