"""When a job with parts is finished, how a part's candidates are split, and its seed. No database."""

from __future__ import annotations

import pytest

from assetpipe.gates.service import PART_SEED_STRIDE, part_seed
from assetpipe.parts import settled_status
from assetpipe.stages.concept import (
    REGENERATION_STRIDE,
    concept_seed,
    part_instruction,
    split_methods,
)


@pytest.mark.parametrize(
    ("mode", "parts", "status"),
    [
        # a single: its one part decides, as the four old copies did
        ("single", ["CATALOGED"], "DONE"),
        ("single", ["QUARANTINED"], "FAILED"),
        ("single", ["FAILED"], "FAILED"),
        ("single", ["REJECTED"], "KILLED"),
        ("single", ["PROCESSING"], None),
        ("single", ["ASSET_REVIEW"], None),
        # a kit waits for every part, then goes to the kit gate with what it has
        ("kit", ["CATALOGED", "GENERATING"], None),
        ("kit", ["CATALOGED", "CONCEPT_REVIEW"], None),
        ("kit", ["CATALOGED", "CATALOGED"], "KIT_REVIEW"),
        ("kit", ["CATALOGED", "QUARANTINED", "REJECTED"], "KIT_REVIEW"),
        ("kit", ["REJECTED", "QUARANTINED"], "FAILED"),
        ("kit", ["REJECTED", "REJECTED", "KILLED"], "KILLED"),
        # the meshless part Back left behind, rejected when the job became a kit
        ("kit", ["REJECTED", "CATALOGED"], "KIT_REVIEW"),
        (None, [], None),
    ],
)
def test_a_job_settles_once_no_part_can_change(mode: str | None, parts: list[str], status: str | None) -> None:
    assert settled_status(mode, parts) == status


@pytest.mark.parametrize(
    ("n", "can_edit", "split"),
    [(4, True, (2, 2)), (3, True, (1, 2)), (1, True, (0, 1)), (4, False, (0, 4))],
)
def test_a_part_gets_candidates_from_the_anchor_and_from_the_style(n: int, can_edit: bool, split: tuple) -> None:
    assert split_methods(n, can_edit) == split


def test_a_parts_seeds_never_meet_the_anchors() -> None:
    job_seed = 42
    anchor_seeds = {concept_seed(job_seed, r) + i for r in range(100) for i in range(4)}
    for index in range(12):
        seed = part_seed(job_seed, index)
        assert seed - job_seed >= PART_SEED_STRIDE > REGENERATION_STRIDE * 100
        part_seeds = {concept_seed(seed, r) + i for r in range(100) for i in range(4)}
        assert not part_seeds & anchor_seeds


def test_the_anchor_is_asked_for_the_part_alone() -> None:
    assert part_instruction("a single thruster.") == (
        "Draw only this one part, on its own, with nothing else from the image: a single thruster")


def test_validate_reads_a_kit_parts_plan_for_the_k_clauses() -> None:
    from assetpipe.stages.validate import kit_expectation

    assert kit_expectation(None, None) == {}
    part = {"pivot": {"x": "min", "y": "min", "z": "max"}, "box_m": {"width": 3, "height": 2, "depth": 0.25}}
    assert kit_expectation(part, {"stretch_worst": 0.04}) == {
        "pivot": ("min", "min", "max"), "box": (3, 2, 0.25), "stretch": 0.04}
    assert kit_expectation({**part, "box_m": None}, None) == {"pivot": ("min", "min", "max"), "box": None,
                                                               "stretch": None}
