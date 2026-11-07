"""The concept stage, run through the real worker against a real Postgres.

The provider is the LocalFixtureProvider over a tiny fake fixtures folder:
the stage only needs images to exist, not to be real PNGs.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from assetpipe.config import Settings
from assetpipe.providers.base import ProviderCapabilities
from assetpipe.providers.fixture import LocalFixtureProvider
from assetpipe.queue.tasks import NewTask, enqueue, register_worker
from assetpipe.stages.concept import make_concept_stage
from assetpipe.worker.worker import run_once

NAMES = ("cannon-mobile", "ship-pirate-medium", "tree-park-pine-large")


@pytest.fixture(autouse=True)
def worker(engine: Engine, settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)


@pytest.fixture
def provider(tmp_path: Path) -> LocalFixtureProvider:
    root = tmp_path / "fixtures"
    for name in NAMES:
        for folder, suffix in (("source", ".glb"), ("images", ".png")):
            path = root / folder / f"{name}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{folder} {name}")
    return LocalFixtureProvider(root)


@pytest.fixture
def concept_task(engine: Engine, job_id: UUID) -> UUID:
    with engine.begin() as conn:
        return enqueue(conn, NewTask("concept", job_id))


def run_concept(engine: Engine, settings: Settings, providers: dict) -> None:
    assert run_once(engine, settings, {"concept": make_concept_stage(providers)}) is True


def job_row(engine: Engine, job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT status, concept_paths, provider_model_version, seed FROM jobs WHERE id = :id"
            ),
            {"id": job_id},
        ).one()


def task_row(engine: Engine, task_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status, last_error FROM tasks WHERE id = :id"), {"id": task_id}
        ).one()


def test_concepts_are_stored_and_the_job_waits_for_review(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID,
) -> None:
    run_concept(engine, settings, {"fixture": provider})

    assert task_row(engine, concept_task).status == "succeeded"
    job = job_row(engine, job_id)
    assert job.status == "CONCEPT_REVIEW"
    assert job.provider_model_version == provider.model_version

    candidates = job.concept_paths
    # 3 fixture assets, so 3 candidates: as many as the provider can make distinct.
    assert [c["seed"] for c in candidates] == [job.seed + i for i in range(3)]
    for candidate in candidates:
        assert not Path(candidate["path"]).is_absolute()  # portable across containers
        assert (settings.storage_dir / candidate["path"]).is_file()


@pytest.mark.parametrize("regenerations", [1, 2])
def test_each_regenerate_starts_a_new_round_of_seeds(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID, record_decision, regenerations: int,
) -> None:
    for _ in range(regenerations):
        record_decision(job_id, gate="concept", decision="regenerate")

    run_concept(engine, settings, {"fixture": provider})

    job = job_row(engine, job_id)
    first = job.seed + 1000 * regenerations  # no overlap with any earlier round
    assert [c["seed"] for c in job.concept_paths] == [first, first + 1, first + 2]


def test_candidates_shown_at_the_gate_are_all_different(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID,
) -> None:
    run_concept(engine, settings, {"fixture": provider})

    images = [(settings.storage_dir / c["path"]).read_bytes() for c in job_row(engine, job_id).concept_paths]
    assert len(set(images)) == len(images)


def test_generation_cost_is_recorded(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID,
) -> None:
    run_concept(engine, settings, {"fixture": provider})

    with engine.connect() as conn:
        costs = conn.execute(
            text("SELECT task_id, provider, kind, quantity, cost_usd FROM cost_events "
                 "WHERE job_id = :id ORDER BY kind"),
            {"id": job_id},
        ).all()
    # The images, and the GPU time that drew them: none here, so free
    assert [tuple(c) for c in costs] == [
        (concept_task, "fixture", "gpu_seconds", 0, 0),
        (concept_task, "fixture", "image_generation", 3, None),
    ]


def test_nothing_runs_past_the_gate(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, concept_task: UUID
) -> None:
    run_concept(engine, settings, {"fixture": provider})
    with engine.connect() as conn:
        others = conn.execute(text("SELECT count(*) FROM tasks WHERE stage <> 'concept'")).scalar_one()
    assert others == 0  # the mesh task is the concept gate's to create


def test_a_job_killed_meanwhile_stays_killed(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID,
) -> None:
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": job_id})

    run_concept(engine, settings, {"fixture": provider})

    job = job_row(engine, job_id)
    assert (job.status, job.concept_paths) == ("KILLED", None)
    with engine.connect() as conn:
        costs = conn.execute(
            text("SELECT count(*) FROM cost_events WHERE job_id = :id"), {"id": job_id}
        ).scalar_one()
    assert costs == 2  # the images were generated, so they and their GPU time were paid for


def test_concept_count_respects_the_provider_limit(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID, monkeypatch: pytest.MonkeyPatch,
) -> None:
    limited = ProviderCapabilities(
        text_conditioning=True, pbr_output=False, poly_target=False,
        multi_view_input=False, max_concepts=2,
    )
    monkeypatch.setattr(provider, "capabilities", lambda: limited)

    run_concept(engine, settings, {"fixture": provider})
    assert len(job_row(engine, job_id).concept_paths) == 2


def test_unknown_provider_fails_the_task(
    engine: Engine, settings: Settings, job_id: UUID, concept_task: UUID
) -> None:
    run_concept(engine, settings, {})

    task = task_row(engine, concept_task)
    assert task.status == "queued"  # retried later
    assert "no provider named 'fixture'" in task.last_error
    assert job_row(engine, job_id).status == "QUEUED"


class RecordingProvider:
    """The fixture provider, remembering the prompt each round was drawn from."""

    def __init__(self, inner: LocalFixtureProvider) -> None:
        self.inner = inner
        self.prompts: list[str] = []

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def generate_concepts(self, prompt: str, n: int, seed: int, out_dir: Path):
        self.prompts.append(prompt)
        return self.inner.generate_concepts(prompt, n, seed, out_dir)


def test_a_requested_profile_stages_the_concepts(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID,
) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET prompt = 'a steel sword.', requested_profile = 'handheld' WHERE id = :id"),
            {"id": job_id},
        )
    recording = RecordingProvider(provider)
    run_concept(engine, settings, {"fixture": recording})

    staging = "standing upright on its end, handle at the bottom, its whole length in view"
    assert recording.prompts == [f"a steel sword, {staging}"]
    assert all(c["staging"] == staging for c in job_row(engine, job_id).concept_paths)


def test_a_suggested_profile_does_not_stage_the_first_round(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID,
) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET prompt = 'a steel sword', suggested_profile = 'handheld', "
                 "suggested_mode = 'single', classifier_version = 'keywords-1', classifier_status = 'ok' "
                 "WHERE id = :id"),
            {"id": job_id},
        )
    recording = RecordingProvider(provider)
    run_concept(engine, settings, {"fixture": recording})

    assert recording.prompts == ["a steel sword"]
    assert all("staging" not in c for c in job_row(engine, job_id).concept_paths)


def test_a_profile_picked_at_a_regenerate_stages_the_next_round(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    concept_task: UUID,
) -> None:
    """The requested vehicle drew wheels on a boat; the reviewer picked handheld (or
    anything else) at the regenerate, and the next round follows that pick."""
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET prompt = 'a steel sword', requested_profile = 'vehicle' WHERE id = :id"),
                     {"id": job_id})
        conn.execute(
            text("INSERT INTO gate_decisions (job_id, gate, decision, reason, decided_by, subject) "
                 "VALUES (:id, 'concept', 'regenerate', 'wrong kind', 'user', CAST(:s AS jsonb))"),
            {"id": job_id, "s": json.dumps({"prompt": "a steel sword", "candidates": [], "chosen": None,
                                            "chosen_profile": "handheld"})},
        )
    recording = RecordingProvider(provider)
    run_concept(engine, settings, {"fixture": recording})

    staging = "standing upright on its end, handle at the bottom, its whole length in view"
    assert recording.prompts == [f"a steel sword, {staging}"]
