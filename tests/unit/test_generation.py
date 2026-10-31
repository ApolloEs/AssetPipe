"""Generation settings: the table every check uses, and which level wins."""

from __future__ import annotations

import pytest

from assetpipe import generation
from assetpipe.generation import TRELLIS_PIPELINE_TYPES, check, resolve


@pytest.mark.parametrize("kind", TRELLIS_PIPELINE_TYPES)
def test_every_trellis2_resolution_is_valid(kind: str) -> None:
    assert check("trellis2", {"pipeline_type": kind}) == []
    assert check("fixture", {"pipeline_type": kind}) == []  # the fixture stands in for trellis2


def test_no_settings_at_all_are_valid() -> None:
    assert check("trellis2", {}) == []


@pytest.mark.parametrize(
    ("provider", "values", "message"),
    [
        ("meshy", {"pipeline_type": "512"}, "provider 'meshy' takes no generation settings"),
        ("trellis2", ["512"], "must be an object"),
        ("trellis2", {"pipeline_type": "1536_cascade"}, "pipeline_type must be one of '512', '1024', '1024_cascade'"),
        ("trellis2", {"pipeline_type": 512}, "must be one of '512'"),  # a number is not the setting
        ("trellis2", {"steps": "12"}, "unknown generation setting 'steps' for trellis2"),
    ],
)
def test_bad_settings_are_named(provider: str, values: object, message: str) -> None:
    (error,) = check(provider, values)
    assert message in error


def test_every_problem_is_reported() -> None:
    assert len(check("trellis2", {"steps": "12", "pipeline_type": "2048"})) == 2


GATE = {"pipeline_type": "1024"}
JOB = {"pipeline_type": "1024_cascade"}
PROFILE = {"pipeline_type": "512"}


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        ({"gate": GATE, "job": JOB, "profile": PROFILE}, (GATE, "gate")),
        ({"gate": None, "job": JOB, "profile": PROFILE}, (JOB, "job")),
        ({"gate": None, "job": None, "profile": PROFILE}, (PROFILE, "profile")),
        ({"gate": None, "job": {}, "profile": PROFILE}, (PROFILE, "profile")),  # an empty block names nothing
        ({"gate": None, "job": None, "profile": None}, ({}, "default")),
    ],
)
def test_the_most_specific_level_wins(levels: dict, expected: tuple) -> None:
    assert resolve(**levels) == expected


def test_resolve_returns_a_copy() -> None:
    settings, _ = resolve(gate=None, job=JOB, profile=None)
    settings["pipeline_type"] = "512"
    assert JOB["pipeline_type"] == "1024_cascade"


def test_every_source_is_named() -> None:
    assert generation.SOURCES == ("gate", "job", "profile", "default")
