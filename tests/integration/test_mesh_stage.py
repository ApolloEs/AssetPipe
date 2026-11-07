"""The mesh stage, run through the real worker against a real Postgres.

The fixture provider serves a small real GLB built here (fixtures/generated/
is gitignored, so tests cannot rely on dirty.py having run). It carries a
degenerate and a duplicate face, so the count can prove it is taken as the
mesh arrived, unrepaired.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
import trimesh
from sqlalchemy import Engine, text

from assetpipe.config import PROJECT_ROOT, Settings
from assetpipe.providers.base import MeshParams, RawMesh
from assetpipe.providers.fixture import LocalFixtureProvider
from assetpipe.queue.tasks import NewTask, enqueue, register_worker
from assetpipe.stages.mesh import make_mesh_stage
from assetpipe.worker.worker import run_once

NAME = "crate"
CHOSEN = "concepts/chosen.png"


def damaged_box() -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    faces = np.vstack([box.faces, box.faces[:1], [[0, 0, 1]]])  # duplicate + degenerate
    return trimesh.Trimesh(vertices=box.vertices, faces=faces, process=False)


@pytest.fixture
def raw_faces() -> int:
    return len(damaged_box().faces)  # 12 + 2


@pytest.fixture
def provider(tmp_path: Path) -> LocalFixtureProvider:
    root = tmp_path / "fixtures"
    for folder in ("source", "images", "generated"):
        (root / folder).mkdir(parents=True)
    (root / "source" / f"{NAME}.glb").write_text("clean original")
    (root / "images" / f"{NAME}.png").write_text("preview of a crate")
    (root / "generated" / f"{NAME}.glb").write_bytes(damaged_box().export(file_type="glb"))
    return LocalFixtureProvider(root)


@pytest.fixture(autouse=True)
def worker(engine: Engine, settings: Settings) -> None:
    with engine.begin() as conn:
        register_worker(conn, settings.worker_id, "test-host", 1)


@pytest.fixture
def mesh_task(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    part_job_id: UUID,
) -> UUID:
    """The state the concept gate leaves: the chosen image in storage, the part pointing at it."""
    chosen = settings.storage_dir / CHOSEN
    chosen.parent.mkdir(parents=True)
    shutil.copyfile(provider._assets[0].image, chosen)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET source_image_path = :p WHERE id = :id"),
            {"p": CHOSEN, "id": part_job_id},
        )
        return enqueue(conn, NewTask("mesh", job_id, part_job_id))


def run_mesh(engine: Engine, settings: Settings, provider) -> None:
    assert run_once(engine, settings, {"mesh": make_mesh_stage({"fixture": provider})}) is True


def part_row(engine: Engine, part_job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status, raw_mesh_path, raw_tri_count FROM part_jobs WHERE id = :id"),
            {"id": part_job_id},
        ).one()


def cost_rows(engine: Engine, part_job_id: UUID):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT task_id, kind, quantity, cost_usd, gpu_session_id FROM cost_events WHERE part_job_id = :id"),
            {"id": part_job_id},
        ).all()


def test_raw_mesh_is_measured_as_it_arrived_and_awaits_review(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID,
    mesh_task: UUID, raw_faces: int,
) -> None:
    run_mesh(engine, settings, provider)

    part = part_row(engine, part_job_id)
    assert part.status == "ASSET_REVIEW"
    assert part.raw_tri_count == raw_faces  # the degenerate and duplicate faces counted too
    assert not Path(part.raw_mesh_path).is_absolute()
    assert (settings.storage_dir / part.raw_mesh_path).is_file()


def test_the_providers_up_axis_is_stored_for_the_gate(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID,
    mesh_task: UUID,
) -> None:
    sidecar = provider._assets[0].raw_mesh.with_suffix(".json")
    sidecar.write_text('{"up_axis": "+Z"}')
    run_mesh(engine, settings, provider)
    with engine.connect() as conn:
        up = conn.execute(
            text("SELECT raw_up_axis FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()
    assert up == "+Z"


def test_an_unknown_up_axis_is_stored_as_null(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID,
    mesh_task: UUID,
) -> None:
    run_mesh(engine, settings, provider)  # this fixture folder has no sidecar
    with engine.connect() as conn:
        up = conn.execute(
            text("SELECT raw_up_axis FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()
    assert up is None


def test_gpu_time_is_recorded_even_when_zero(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID,
    mesh_task: UUID,
) -> None:
    run_mesh(engine, settings, provider)

    [cost] = cost_rows(engine, part_job_id)
    # The fixture runs here: measured, and free, on no GPU session
    assert tuple(cost) == (mesh_task, "gpu_seconds", 0, 0, None)


def test_a_part_rejected_meanwhile_stays_rejected(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID,
    mesh_task: UUID,
) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id"), {"id": part_job_id}
        )

    run_mesh(engine, settings, provider)

    part = part_row(engine, part_job_id)
    assert (part.status, part.raw_mesh_path) == ("REJECTED", None)
    assert len(cost_rows(engine, part_job_id)) == 1  # the generation still happened


def test_nothing_runs_past_the_asset_gate(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, mesh_task: UUID
) -> None:
    run_mesh(engine, settings, provider)
    with engine.connect() as conn:
        others = conn.execute(text("SELECT stage FROM tasks WHERE stage <> 'mesh'")).scalars().all()
    # Only the gate's preview: the normalize task is the asset gate's to create
    assert others == ["preview"]


class SeedRecorder:
    """Wraps a provider and remembers the seed each mesh was asked for.

    The fixture serves one mesh per asset whatever the seed, so the seed
    passed in is what proves a regenerate asks for something new.
    """

    def __init__(self, inner: LocalFixtureProvider) -> None:
        self.inner = inner
        self.name = inner.name
        self.model_version = inner.model_version
        self.seeds: list[int] = []
        self.targets: list[int | None] = []
        self.pipeline_types: list[str | None] = []

    def generate_mesh(self, image: Path, params: MeshParams, out_dir: Path) -> RawMesh:
        self.seeds.append(params.seed)
        self.targets.append(params.target_triangles)
        self.pipeline_types.append(params.pipeline_type)
        return self.inner.generate_mesh(image, params, out_dir)


def test_the_provider_is_asked_for_a_mesh_near_the_profile_budget(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, mesh_task: UUID
) -> None:
    """1.5x the prop profile's 20,000: normalize then trims a third, never tenfold."""
    recorder = SeedRecorder(provider)
    run_mesh(engine, settings, recorder)
    assert recorder.targets == [30000]


@pytest.mark.parametrize("regenerations", [0, 1, 2])
def test_each_asset_regenerate_asks_for_the_next_seed(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    part_job_id: UUID, mesh_task: UUID, record_decision, regenerations: int,
) -> None:
    for _ in range(regenerations):
        record_decision(job_id, gate="asset", decision="regenerate", part_job_id=part_job_id)
    # Concept-gate history must not shift the mesh seed.
    record_decision(job_id, gate="concept", decision="regenerate")

    recorder = SeedRecorder(provider)
    run_mesh(engine, settings, recorder)

    with engine.connect() as conn:
        base = conn.execute(text("SELECT seed FROM jobs WHERE id = :id"), {"id": job_id}).scalar_one()
    assert recorder.seeds == [base + regenerations]


class GarbageProvider:
    """Returns something that is not a mesh at all."""

    name = "fixture"
    model_version = "garbage-1"

    def generate_mesh(self, image: Path, params: MeshParams, out_dir: Path) -> RawMesh:
        target = out_dir / "raw.glb"
        target.write_text("this is not a mesh")
        return RawMesh(path=target)


def test_an_unreadable_mesh_fails_the_attempt(
    engine: Engine, settings: Settings, part_job_id: UUID, mesh_task: UUID
) -> None:
    run_mesh(engine, settings, GarbageProvider())

    with engine.connect() as conn:
        task = conn.execute(
            text("SELECT status, last_error FROM tasks WHERE id = :id"), {"id": mesh_task}
        ).one()
    assert task.status == "queued"  # retried after backoff
    assert "unreadable mesh" in task.last_error
    assert part_row(engine, part_job_id).status == "GENERATING"


# --- generation settings (decision 0010) ---------------------------------------------


def made_with(engine: Engine, part_job_id: UUID) -> dict:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT mesh_generation FROM part_jobs WHERE id = :id"), {"id": part_job_id}
        ).scalar_one()


def set_job_generation(engine: Engine, job_id: UUID, values: dict) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE jobs SET generation = CAST(:g AS jsonb) WHERE id = :id"),
            {"g": json.dumps(values), "id": job_id},
        )


def test_without_any_setting_the_provider_s_default_is_recorded(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID, mesh_task: UUID
) -> None:
    # The committed prop profile names a trellis2 setting, none for the fixture
    recorder = SeedRecorder(provider)
    run_mesh(engine, settings, recorder)
    assert recorder.pipeline_types == [None]
    assert made_with(engine, part_job_id) == {"source": "default", "seed": 42, "target_triangles": 30000}


def test_the_job_s_setting_reaches_the_provider_and_is_recorded(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    part_job_id: UUID, mesh_task: UUID,
) -> None:
    set_job_generation(engine, job_id, {"pipeline_type": "1024"})
    recorder = SeedRecorder(provider)
    run_mesh(engine, settings, recorder)
    assert recorder.pipeline_types == ["1024"]
    assert made_with(engine, part_job_id) == {
        "pipeline_type": "1024", "source": "job", "seed": 42, "target_triangles": 30000,
    }


def test_the_profile_s_setting_applies_when_the_job_names_none(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID,
    mesh_task: UUID, tmp_path: Path,
) -> None:
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    prop = (PROJECT_ROOT / "profiles" / "prop.yaml").read_text(encoding="utf-8")
    # The committed file ends inside its generation block: one more provider
    (profiles / "prop.yaml").write_text(prop + '  fixture:\n    pipeline_type: "1024_cascade"\n', encoding="utf-8")
    recorder = SeedRecorder(provider)
    run_mesh(engine, dataclasses.replace(settings, profiles_dir=profiles), recorder)
    assert recorder.pipeline_types == ["1024_cascade"]
    assert made_with(engine, part_job_id)["source"] == "profile"


def test_an_asset_gate_regenerate_overrides_the_job_s_setting(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    part_job_id: UUID, mesh_task: UUID, record_decision,
) -> None:
    set_job_generation(engine, job_id, {"pipeline_type": "1024"})
    record_decision(
        job_id, gate="asset", decision="regenerate", part_job_id=part_job_id,
        subject={"raw_mesh": "tasks/x/1/raw.glb", "raw_tri_count": 12, "pipeline_type": "512"},
    )
    recorder = SeedRecorder(provider)
    run_mesh(engine, settings, recorder)
    assert recorder.pipeline_types == ["512"]
    assert made_with(engine, part_job_id) | {"seed": None} == {
        "pipeline_type": "512", "source": "gate", "seed": None, "target_triangles": 30000,
    }


def test_a_regenerate_without_a_choice_falls_back_to_the_job(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, job_id: UUID,
    part_job_id: UUID, mesh_task: UUID, record_decision,
) -> None:
    set_job_generation(engine, job_id, {"pipeline_type": "1024"})
    record_decision(
        job_id, gate="asset", decision="regenerate", part_job_id=part_job_id,
        subject={"raw_mesh": "tasks/x/1/raw.glb", "raw_tri_count": 12, "pipeline_type": None},
    )
    run_mesh(engine, settings, provider)
    assert made_with(engine, part_job_id)["source"] == "job"


class MeasuringProvider(SeedRecorder):
    """Reports its own default and what it measured, as trellis2 does."""

    STATS = {"sampled_faces": 1_200_000, "sample_seconds": 20.5, "export_seconds": 9.1, "peak_vram_gb": 11.3}

    def generate_mesh(self, image: Path, params: MeshParams, out_dir: Path) -> RawMesh:
        raw = super().generate_mesh(image, params, out_dir)
        return dataclasses.replace(
            raw, settings={"pipeline_type": params.pipeline_type or "512"}, stats=dict(self.STATS)
        )


def test_the_provider_s_default_and_measurements_are_recorded(
    engine: Engine, settings: Settings, provider: LocalFixtureProvider, part_job_id: UUID, mesh_task: UUID
) -> None:
    run_mesh(engine, settings, MeasuringProvider(provider))
    assert made_with(engine, part_job_id) == {
        "pipeline_type": "512", "source": "default", "seed": 42, "target_triangles": 30000,
        **MeasuringProvider.STATS,
    }
