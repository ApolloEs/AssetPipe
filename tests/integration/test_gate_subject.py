"""gate_decisions.subject (migration 0002): every decision records what was shown.

The database itself refuses a decision without its context, so no gate code
can forget to record it.
"""

from __future__ import annotations

from uuid import UUID

import pytest
from sqlalchemy.exc import IntegrityError

CANDIDATES = [{"path": "tasks/t/1/concept-0.png", "seed": 42}]


def concept_subject(chosen: str | None) -> dict:
    return {"prompt": "a wooden crate", "candidates": CANDIDATES, "chosen": chosen}


def test_concept_accept_records_the_chosen_image(job_id: UUID, record_decision) -> None:
    record_decision(
        job_id, gate="concept", decision="accept", confirmed_mode="single",
        subject=concept_subject("tasks/t/1/concept-0.png"),
    )


def test_concept_accept_without_a_chosen_image_is_refused(job_id: UUID, record_decision) -> None:
    with pytest.raises(IntegrityError, match="ck_gate_decisions_concept_chosen"):
        record_decision(
            job_id, gate="concept", decision="accept", confirmed_mode="single",
            subject=concept_subject(None),
        )


def test_concept_regenerate_records_the_set_turned_down(job_id: UUID, record_decision) -> None:
    record_decision(job_id, gate="concept", decision="regenerate", subject=concept_subject(None))


def test_concept_regenerate_cannot_claim_a_choice(job_id: UUID, record_decision) -> None:
    with pytest.raises(IntegrityError, match="ck_gate_decisions_concept_chosen"):
        record_decision(
            job_id, gate="concept", decision="regenerate",
            subject=concept_subject("tasks/t/1/concept-0.png"),
        )


@pytest.mark.parametrize(
    "subject",
    [
        {"candidates": CANDIDATES, "chosen": None},  # no prompt
        {"prompt": "x", "chosen": None},  # no candidates
        {"prompt": "x", "candidates": CANDIDATES},  # no chosen key at all
    ],
)
def test_concept_subject_must_be_complete(job_id: UUID, record_decision, subject: dict) -> None:
    with pytest.raises(IntegrityError, match="ck_gate_decisions_subject_shape"):
        record_decision(job_id, gate="concept", decision="kill", subject=subject)


def test_asset_decision_must_name_the_mesh_reviewed(
    job_id: UUID, part_job_id: UUID, record_decision
) -> None:
    record_decision(job_id, gate="asset", decision="reject", part_job_id=part_job_id)
    with pytest.raises(IntegrityError, match="ck_gate_decisions_subject_shape"):
        record_decision(
            job_id, gate="asset", decision="reject", part_job_id=part_job_id,
            subject={"raw_tri_count": 12},
        )


def test_subject_must_be_an_object(job_id: UUID, record_decision) -> None:
    # An array also fails the shape check; either name is a correct refusal.
    with pytest.raises(IntegrityError, match="ck_gate_decisions_subject_(object|shape)"):
        record_decision(job_id, gate="concept", decision="kill", subject=["not", "an", "object"])
