"""The offline classifier: profile keywords matched against the prompt's words

Used when no API key is configured. Crude on purpose: it never calls out, it
never fails on a valid profile set, and its version keeps its agreement rate
apart from the LLM's on the dashboard.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from assetpipe.classifier.base import ClassifierError, Suggestion, checked
from assetpipe.contract.profile import Profile

WORD = re.compile(r"[a-z]+")

# Kit only on an explicit ask: the bias is toward single. Each entry is a run
# of words that must appear in that order.
KIT_PHRASES = (
    ("kit",), ("modular",), ("interior",), ("set", "of"), ("opening", "door"),
)


def words(prompt: str) -> list[str]:
    return WORD.findall(prompt.lower())


def _forms(word: str) -> set[str]:
    """The word and its likely singulars: trees -> tree, bushes -> bush."""
    forms = {word}
    if word.endswith("es"):
        forms.add(word[:-2])
    if word.endswith("s"):
        forms.add(word[:-1])
    return forms


def _phrase_in(phrase: tuple[str, ...], prompt_forms: list[set[str]]) -> bool:
    n = len(phrase)
    return any(
        all(phrase[i] in prompt_forms[start + i] for i in range(n))
        for start in range(len(prompt_forms) - n + 1)
    )


class KeywordClassifier:
    billed_as = None

    def __init__(self, default_profile: str = "prop", version_suffix: str = "") -> None:
        # The answer when no keyword matches, like a prop is the plain case
        self.default_profile = default_profile
        # build_classifier adds the profiles it chooses among (profiles_version)
        self.version = "keywords-1" + (f"+{version_suffix}" if version_suffix else "")

    def classify(self, prompt: str, profiles: Sequence[Profile]) -> Suggestion:
        prompt_forms = [_forms(w) for w in words(prompt)]
        every_form = set().union(*prompt_forms)

        matches = {p.name: sorted(set(p.keywords) & every_form) for p in profiles}
        best = max((len(m) for m in matches.values()), default=0)
        if best == 0:
            if self.default_profile not in matches:
                raise ClassifierError(f"no keyword matched and no {self.default_profile!r} profile")
            profile = self.default_profile
            profile_reason = f"no profile keyword matched, so {profile}"
        else:
            tied = [name for name, m in matches.items() if len(m) == best]
            # A tie goes to the default, then to the first name: always the same answer
            profile = self.default_profile if self.default_profile in tied else sorted(tied)[0]
            profile_reason = f"{', '.join(matches[profile])} → {profile}"

        kit_words = [" ".join(p) for p in KIT_PHRASES if _phrase_in(p, prompt_forms)]
        if kit_words:
            mode, mode_reason = "kit", f"{', '.join(kit_words)} → kit"
        else:
            mode, mode_reason = "single", "no kit words → single"

        return checked(mode, profile, f"{profile_reason}; {mode_reason}", profiles)
