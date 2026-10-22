"""The mode and profile classifier. build_classifier is the one place it is chosen."""

from __future__ import annotations

from assetpipe.classifier.base import Classifier
from assetpipe.classifier.keywords import KeywordClassifier
from assetpipe.config import Settings


def build_classifier(settings: Settings) -> Classifier:
    """Claude when a key is configured, otherwise the offline keyword matcher."""
    if not settings.anthropic_api_key:
        return KeywordClassifier()

    import anthropic

    from assetpipe.classifier.haiku import TIMEOUT_SECONDS, HaikuClassifier

    # One retry: a job waits for the gate anyway, but a dead API should
    # fail fast rather than hold a lease for minutes.
    client = anthropic.Anthropic(
        api_key=settings.anthropic_api_key, timeout=TIMEOUT_SECONDS, max_retries=1
    )
    return HaikuClassifier(client, settings.classifier_model)
