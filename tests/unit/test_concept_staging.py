"""Concept staging: which profile's phrase a round of concepts uses, and how it joins the prompt."""

from __future__ import annotations

import pytest

from assetpipe.stages.concept import staged_prompt, staging_profile


@pytest.mark.parametrize(
    ("requested", "suggested", "first_round", "expected"),
    [
        ("handheld", None, True, "handheld"),
        ("handheld", "prop", True, "handheld"),  # the request wins over the classifier
        ("handheld", "prop", False, "handheld"),
        (None, "character", True, None),  # the classifier races the first round: never used there
        (None, "character", False, "character"),  # known by a regenerate
        (None, None, False, None),
    ],
)
def test_which_profile_stages_a_round(
    requested: str | None, suggested: str | None, first_round: bool, expected: str | None
) -> None:
    assert staging_profile(requested, suggested, first_round) == expected


def test_the_staging_follows_the_prompt() -> None:
    assert staged_prompt("a steel sword. ", "standing upright, handle at the bottom") == (
        "a steel sword, standing upright, handle at the bottom"
    )


def test_without_staging_the_prompt_is_untouched() -> None:
    assert staged_prompt("a wooden crate.", "") == "a wooden crate."
